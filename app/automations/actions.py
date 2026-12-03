"""Doing what an automation says. Returns what to keep on the run; raises `ActionError` with a
message that is safe to store and show."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from app.agents.profiles import get_agent, options_for
from app.agents.service import AgenticAnswerService
from app.api.answer import policy_of
from app.api.memory import load_facts
from app.automations import outbound
from app.automations.specs import ACTION, PostSummaryAction, RefreshSourceAction, RunAgentAction
from app.core import quota, secrets_box
from app.core.errors import AppError
from app.db.models import (
    Automation,
    Collection,
    Source,
    SourceStatus,
    User,
    Workspace,
    WorkspaceMember,
)
from app.generate.memory import facts_for_prompt

if TYPE_CHECKING:
    from fastapi import FastAPI

MAX_TITLES = 20


class ActionError(Exception):
    pass


def prompt_with_documents(prompt: str, detail: dict[str, Any]) -> str:
    titles = [str(d.get("title", "")) for d in detail.get("documents", [])][:MAX_TITLES]
    if not titles:
        return prompt
    return f"{prompt}\n\nNew documents: {', '.join(titles)}"[:4000]


async def ask_agent(app: FastAPI, automation: Automation, agent_id: uuid.UUID, question: str):
    """One question to a saved agent, exactly as the API would answer it."""
    settings = app.state.settings
    await quota.spend(app.state.sessionmaker, settings, automation.workspace_id, "question")
    async with app.state.sessionmaker() as session:
        workspace = await session.get(Workspace, automation.workspace_id)
        agent = await get_agent(session, workspace.id, agent_id)
        options = await options_for(
            session, agent, has_reranker=app.state.providers.reranker is not None
        )
        policy = policy_of(workspace)
        facts = facts_for_prompt(await load_facts(session, workspace.id), settings.memory_max_facts)
        service = AgenticAnswerService(
            app.state.providers, app.state.blobs, settings, app.state.sessionmaker
        )
        prepared = await service.prepare(session, workspace.id, options, policy)
        done = None
        async for event in service.run(
            session,
            workspace.id,
            question,
            prepared,
            policy,
            facts=facts,
            user_id=automation.created_by,
        ):
            if event.name == "error":
                raise ActionError(event.data.get("message") or "The answer failed")
            if event.name == "done":
                done = event.data
        if done is None:
            raise ActionError("The answer ended without a result")
        return agent.name, done


def kept(agent_name: str, question: str, done: dict[str, Any]) -> dict[str, Any]:
    return {
        "agent": agent_name,
        "question": question,
        "answer": done.get("answer", ""),
        "abstained": bool(done.get("abstained")),
        "refused": bool(done.get("refused")),
        "citations": [
            {"label": c.get("label"), "title": c.get("title"), "page": c.get("page")}
            for c in done.get("citations", [])
        ],
        "run_id": done.get("run_id"),
    }


async def member_email(app: FastAPI, workspace_id: uuid.UUID, address: str) -> str | None:
    """The address, if it belongs to a member of the workspace. Email only ever goes to members,
    so an automation cannot be used to send mail to strangers."""
    async with app.state.sessionmaker() as session:
        return (
            await session.execute(
                select(User.email)
                .join(WorkspaceMember, WorkspaceMember.user_id == User.id)
                .where(
                    WorkspaceMember.workspace_id == workspace_id,
                    User.email == address.strip().lower(),
                )
            )
        ).scalar_one_or_none()


async def deliver(
    app: FastAPI, automation: Automation, action: PostSummaryAction, result: dict[str, Any]
) -> str:
    settings = app.state.settings
    if action.channel == "email":
        to = await member_email(app, automation.workspace_id, action.to or "")
        if to is None:
            raise ActionError("The email address is no longer a member of this workspace")
        sources = "\n".join(
            f"[{c['label']}] {c['title']}" + (f", page {c['page']}" if c["page"] else "")
            for c in result["citations"]
        )
        body = result["answer"] + (f"\n\nSources\n{sources}" if sources else "")
        await app.state.send_email(settings, to, f"Atlas: {automation.name}", body)
        return "Sent by email"
    payload = (
        outbound.slack_payload(automation.name, result["answer"])
        if action.channel == "slack"
        else {"automation": automation.name, **result}
    )
    try:
        url = secrets_box.unseal(action.url or "", settings)
    except secrets_box.SecretUnreadable:
        raise ActionError("The address cannot be read; enter it again") from None
    await app.state.post_webhook(url, payload, settings=settings, resolver=app.state.url_resolver)
    return "Posted to Slack" if action.channel == "slack" else "Posted to the webhook"


async def refresh_source(app: FastAPI, automation: Automation, source_id: uuid.UUID) -> dict:
    async def find(session):
        return (
            await session.execute(
                select(Source)
                .join(Collection, Collection.id == Source.collection_id)
                .where(Source.id == source_id, Collection.workspace_id == automation.workspace_id)
            )
        ).scalar_one_or_none()

    async with app.state.sessionmaker() as session:
        if await find(session) is None:
            raise ActionError("The connector no longer exists")
    runner = app.state.sync_runner
    if not runner.is_running(source_id):
        runner.start(source_id)
    await runner.wait(source_id)
    async with app.state.sessionmaker() as session:
        source = await find(session)
        if source is None:
            raise ActionError("The connector was deleted during the sync")
        if source.status == SourceStatus.FAILED:
            raise ActionError(source.error or "The sync failed")
        counts = {k: v for k, v in (source.stats or {}).items() if isinstance(v, int)}
        return {"source": source.name, "sync": counts}


async def perform(app: FastAPI, automation: Automation, detail: dict[str, Any]) -> dict[str, Any]:
    stored = {k: v for k, v in automation.action.items() if k != "url_hint"}
    action = ACTION.validate_python(stored)
    try:
        if isinstance(action, RefreshSourceAction):
            return await refresh_source(app, automation, action.source_id)
        assert isinstance(action, RunAgentAction | PostSummaryAction)
        question = prompt_with_documents(action.prompt, detail)
        name, done = await ask_agent(app, automation, action.agent_id, question)
        result = kept(name, question, done)
        if isinstance(action, PostSummaryAction):
            # nothing useful to announce: say so on the run instead of posting "not found"
            if result["abstained"] or result["refused"]:
                result["delivery"] = "Not posted: the agent had no answer"
            else:
                result["delivery"] = await deliver(app, automation, action, result)
        return result
    except outbound.DeliveryError as exc:
        raise ActionError(str(exc)) from None
    except AppError as exc:
        raise ActionError(exc.detail) from None
