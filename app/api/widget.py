"""The embeddable chat widget (Phase 10.6).

An admin registers a website: which agent answers there and which origins may embed the chat.
The site key sits in the page's source, so it is public; what protects the workspace is that a
widget agent must be limited to chosen projects, that visitors get a plain search-and-answer (no
tools, no workspace memory), and rate limits and quotas.
"""

from __future__ import annotations

import re
import secrets
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, StringConstraints, field_validator
from sqlalchemy import func, select

from app.agents.profiles import AgentConfig, existing_collections, get_agent, options_for
from app.agents.service import AgenticAnswerService
from app.api.answer import policy_of
from app.core import quota
from app.core.auth import AdminAccess, ViewerAccess
from app.core.deps import SessionDep, SettingsDep
from app.core.errors import BadRequest, Conflict, Forbidden, NotFound, UpstreamError
from app.core.limits import check_rate
from app.db.models import WidgetSite, Workspace
from app.retrieve.transform import Turn
from app.widget.loader import LOADER_JS
from app.widget.page import content_security_policy, render

router = APIRouter(prefix="/workspaces/{workspace_id}/widget-sites", tags=["widget"])
public = APIRouter(tags=["widget"])

MAX_SITES = 20
SITE_SHARE = 5  # a site takes this many times what one visitor may
_SITE_ORIGIN = re.compile(
    r"https://[a-z0-9.\-]+(:\d{1,5})?|http://(localhost|127\.0\.0\.1)(:\d{1,5})?"
)
UNAVAILABLE = "This chat is not available"


class SiteBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    agent_id: uuid.UUID
    allowed_origins: list[str] = Field(min_length=1, max_length=10)
    enabled: bool = True

    @field_validator("allowed_origins")
    @classmethod
    def _origins(cls, origins: list[str]) -> list[str]:
        cleaned = [o.strip().rstrip("/").lower() for o in origins]
        for origin in cleaned:
            # exact origins only: no wildcard, path or plain-http public site
            if not _SITE_ORIGIN.fullmatch(origin):
                raise ValueError(f"{origin!r} must look like https://www.example.com")
        return list(dict.fromkeys(cleaned))


class SiteOut(BaseModel):
    id: uuid.UUID
    name: str
    agent_id: uuid.UUID
    key: str
    allowed_origins: list[str]
    enabled: bool
    created_at: datetime


async def _check_agent(session, workspace_id: uuid.UUID, agent_id: uuid.UUID) -> None:
    agent = await get_agent(session, workspace_id, agent_id)
    config = AgentConfig.model_validate(agent.config or {})
    if not config.collection_ids or not await existing_collections(
        session, workspace_id, config.collection_ids
    ):
        raise BadRequest(
            "A public chat needs an agent that is limited to certain projects; "
            "it must not be able to read everything"
        )


async def _site(session, workspace_id: uuid.UUID, site_id: uuid.UUID) -> WidgetSite:
    site = (
        await session.execute(
            select(WidgetSite).where(
                WidgetSite.id == site_id, WidgetSite.workspace_id == workspace_id
            )
        )
    ).scalar_one_or_none()
    if site is None:
        raise NotFound("Widget site not found")
    return site


def _out(site: WidgetSite) -> SiteOut:
    return SiteOut.model_validate(site, from_attributes=True)


@router.get("", response_model=list[SiteOut])
async def list_sites(access: ViewerAccess, session: SessionDep):
    rows = await session.execute(
        select(WidgetSite)
        .where(WidgetSite.workspace_id == access.workspace.id)
        .order_by(WidgetSite.name, WidgetSite.id)
    )
    return [_out(s) for s in rows.scalars()]


@router.post("", status_code=201, response_model=SiteOut)
async def create_site(body: SiteBody, access: AdminAccess, session: SessionDep):
    total = (
        await session.execute(
            select(func.count())
            .select_from(WidgetSite)
            .where(WidgetSite.workspace_id == access.workspace.id)
        )
    ).scalar_one()
    if total >= MAX_SITES:
        raise Conflict(f"A workspace can hold at most {MAX_SITES} widget sites")
    await _check_agent(session, access.workspace.id, body.agent_id)
    site = WidgetSite(
        id=uuid.uuid4(),
        workspace_id=access.workspace.id,
        key="pk_" + secrets.token_urlsafe(24),
        **body.model_dump(),
    )
    session.add(site)
    await session.commit()
    await session.refresh(site)
    return _out(site)


@router.put("/{site_id}", response_model=SiteOut)
async def update_site(site_id: uuid.UUID, body: SiteBody, access: AdminAccess, session: SessionDep):
    site = await _site(session, access.workspace.id, site_id)
    await _check_agent(session, access.workspace.id, body.agent_id)
    for field, value in body.model_dump().items():
        setattr(site, field, value)
    await session.commit()
    await session.refresh(site)
    return _out(site)


@router.delete("/{site_id}", status_code=204)
async def delete_site(site_id: uuid.UUID, access: AdminAccess, session: SessionDep):
    await session.delete(await _site(session, access.workspace.id, site_id))
    await session.commit()
    return Response(status_code=204)


# ---- what visitors reach -------------------------------------------------------------------------


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]
    history: list[Turn] = Field(default_factory=list, max_length=6)


class Source(BaseModel):
    title: str
    page: int | None


class Reply(BaseModel):
    answer: str
    citations: list[Source]
    abstained: bool


async def _live_site(session, key: str) -> WidgetSite:
    site = (
        await session.execute(select(WidgetSite).where(WidgetSite.key == key))
    ).scalar_one_or_none()
    if site is None or not site.enabled:
        raise NotFound(UNAVAILABLE)
    return site


@public.get("/widget.js", include_in_schema=False)
async def loader() -> Response:
    return Response(
        LOADER_JS,
        media_type="application/javascript",
        headers={"Cache-Control": "public, max-age=300"},
    )


@public.get("/widget/{key}", response_class=HTMLResponse, include_in_schema=False)
async def chat_page(key: str, session: SessionDep):
    site = await _live_site(session, key)
    agent = await get_agent(session, site.workspace_id, site.agent_id)
    config = AgentConfig.model_validate(agent.config or {})
    nonce = secrets.token_urlsafe(16)
    return HTMLResponse(
        render(agent.name, config.suggestions, nonce),
        headers={
            "Content-Security-Policy": content_security_policy(nonce, site.allowed_origins),
            "Cache-Control": "no-store",
        },
    )


@public.post("/widget/{key}/chat", response_model=Reply)
async def chat(
    key: str, body: Question, request: Request, session: SessionDep, settings: SettingsDep
):
    site = await _live_site(session, key)
    # the chat page calls its own origin; another website's script has no business here
    if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
        raise Forbidden("Open the chat through its widget")
    visitor = request.client.host if request.client else "unknown"
    # each visitor first, so one noisy visitor cannot use up the whole site's allowance
    per_minute = settings.widget_requests_per_minute
    check_rate(request, f"widget:{site.id}:{visitor}", per_minute)
    check_rate(request, f"widget:{site.id}", per_minute * SITE_SHARE)
    await quota.spend(request.app.state.sessionmaker, settings, site.workspace_id, "question")

    workspace = await session.get(Workspace, site.workspace_id)
    agent = await get_agent(session, site.workspace_id, site.agent_id)
    # checked again here: the agent may have been widened since the site was registered
    if not AgentConfig.model_validate(agent.config or {}).collection_ids:
        raise Conflict(UNAVAILABLE)
    providers = request.app.state.providers
    options = await options_for(session, agent, has_reranker=providers.reranker is not None)
    options = options.model_copy(
        update={"strategy": "simple", "agent": options.agent.model_copy(update={"tools": []})}
    )
    policy = policy_of(workspace)
    service = AgenticAnswerService(providers, request.app.state.blobs, settings)
    prepared = await service.prepare(
        session, workspace.id, options, policy, has_history=bool(body.history)
    )
    done = None
    # no memory facts: they are notes for members, not for the public
    async for event in service.run(
        session, workspace.id, body.question, prepared, policy, history=body.history
    ):
        if event.name == "error":
            raise UpstreamError("The assistant is not available right now")
        if event.name == "done":
            done = event.data
    if done is None:
        raise UpstreamError("The assistant is not available right now")
    cited = {(c["title"], c.get("page")) for c in done.get("citations", [])}
    return Reply(
        answer=done["answer"],
        citations=[Source(title=t, page=p) for t, p in sorted(cited, key=str)],
        abstained=bool(done.get("abstained") or done.get("refused")),
    )
