"""Answering with a strategy (Phase 5.1, 5.2, 5.10): the entry point the API uses.

`strategy` says how much machinery a question gets:

* `simple`: the Phase 4 pipeline: search once, answer. No router, no run record.
* `auto`: the router classifies the question and picks the cheapest adequate path: small talk gets
  a short reply, a plain lookup the simple pipeline, a comparison or multi-step question the agent,
  and an obviously off-topic question a polite pointer to what the assistant is for.
* `agent`: always the agent loop.

Everything that is not `simple` leaves a run record (`AgentRun`) with the steps taken, written as
they happen, so the UI can show the timeline and a long run can be watched. All strategies yield
the same events as the simple pipeline (`retrieval`, `token`, `citation`, `done`, `error`) plus
`step` events, and the final `done` payload carries `agent` (route, plan, budget) and `run_id`.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Sequence

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents import runs
from app.agents.agent import AgentRunner
from app.agents.recorder import Step
from app.agents.router import (
    REPLIES,
    Route,
    RouteDecision,
    Strategy,
    route_question,
    template_reply,
)
from app.agents.tools import ToolRegistry
from app.core import tracing
from app.core.config import Settings
from app.generate import confidence as conf
from app.generate import prompts
from app.generate.events import Event, split_answer
from app.generate.policy import WorkspacePolicy
from app.generate.service import AnswerService, Prepared, annotate, confidence_dict
from app.providers.base import ChatMessage
from app.providers.errors import ProviderError
from app.providers.registry import Providers
from app.retrieve.transform import Turn
from app.storage import BlobStore

log = logging.getLogger("atlas.agent")

OUT_OF_SCOPE_MESSAGE = (
    "That looks outside what I can help with here: I answer questions using the documents in "
    "this workspace. Try asking about something they cover."
)


class AgenticAnswerService:
    def __init__(
        self,
        providers: Providers,
        blobs: BlobStore | None,
        settings: Settings,
        sessionmaker: async_sessionmaker[AsyncSession] | None = None,
        registry: ToolRegistry | None = None,
    ):
        self._providers = providers
        self._blobs = blobs
        self._settings = settings
        self._sessionmaker = sessionmaker
        self._registry = registry or ToolRegistry()
        self.simple = AnswerService(providers, blobs, settings)

    async def prepare(self, *args, **kwargs) -> Prepared:
        return await self.simple.prepare(*args, **kwargs)

    # -- the entry point ----------------------------------------------------------------------

    async def run(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        question: str,
        prepared: Prepared,
        policy: WorkspacePolicy,
        *,
        history: Sequence[Turn] = (),
        summary_text: str = "",
        facts: Sequence[str] = (),
        user_id: uuid.UUID | None = None,
    ) -> AsyncIterator[Event]:
        model = prepared.options.model
        if model and model != self._providers.llm.model:
            # the same service on the agent's chosen model (prepare() checked it is allowed)
            other = AgenticAnswerService(
                self._providers.for_model(model),
                self._blobs,
                self._settings,
                self._sessionmaker,
                self._registry,
            )
            async for event in other.run(
                session,
                workspace_id,
                question,
                prepared,
                policy,
                history=history,
                summary_text=summary_text,
                facts=facts,
                user_id=user_id,
            ):
                yield event
            return
        strategy = prepared.options.strategy
        if strategy == "simple":
            async for event in self.simple.run(
                session,
                workspace_id,
                question,
                prepared,
                policy,
                history=history,
                summary_text=summary_text,
                facts=facts,
            ):
                yield event
            return

        ctx = self.simple.begin(
            session, workspace_id, question, prepared, policy, history, summary_text, facts
        )
        if ctx.refusal is not None:
            yield Event("done", ctx.refusal)
            return

        run_id = await self._start(workspace_id, user_id, question, prepared)
        handle = tracing.start_span("atlas.answer", strategy=strategy, question_chars=len(question))
        ctx.span = handle
        try:
            async for event in self._dispatch(
                ctx,
                session,
                workspace_id,
                question,
                prepared,
                policy,
                history,
                summary_text,
                facts,
                run_id,
            ):
                if event.name == "step":
                    handle.child(
                        f"atlas.agent.{event.data['kind']}",
                        event.data.get("latency_ms", 0.0),
                        tool=event.data.get("tool") or "",
                    )  # the step's text is left out: it can hold the user's words
                elif event.name == "done":
                    annotate(handle, event.data)
                    handle.set(route=(event.data.get("agent") or {}).get("route", ""))
                yield event
        except asyncio.CancelledError:
            handle.fail(asyncio.CancelledError())
            await self._finish(run_id, "cancelled", error="The client disconnected")
            raise
        finally:
            handle.end()

    async def _dispatch(
        self,
        ctx,
        session,
        workspace_id,
        question,
        prepared,
        policy,
        history,
        summary_text,
        facts,
        run_id,
    ) -> AsyncIterator[Event]:
        strategy = prepared.options.strategy
        steps: list[Step] = []

        async def note(step: Step) -> Event:
            steps.append(step)
            if run_id is not None:
                await runs.add_step(self._sessionmaker, run_id, step)
            return Event("step", step.as_dict())

        if strategy == "agent":
            decision = RouteDecision(
                Route.MULTI_HOP, 1.0, "the request asked for the agent", "rules"
            )
        else:
            decision = await route_question(
                self._providers.llm,
                ctx.asked,
                history=[(t.role, t.content) for t in ctx.turns],
                collections=[(c.name, c.description) for c in prepared.collections],
            )
        yield await note(
            Step(
                seq=1,
                kind="route",
                summary=f"Routed as {decision.route.value} ({decision.source}): {decision.reason}",
                data={
                    "route": decision.route.value,
                    "strategy": decision.strategy.value,
                    "confidence": round(decision.confidence, 2),
                    "source": decision.source,
                    "sub_questions": decision.sub_questions,
                },
            )
        )
        agent_info = {
            "route": decision.route.value,
            "strategy": decision.strategy.value,
            "confidence": decision.confidence,
            "reason": decision.reason,
        }

        try:
            if decision.strategy is Strategy.DIRECT:
                done = await self._direct(ctx, question)
            elif decision.strategy is Strategy.REFUSE:
                done = self.simple._refusal(
                    ctx.base, OUT_OF_SCOPE_MESSAGE, ctx.started, "out_of_scope"
                )
            elif decision.strategy is Strategy.SIMPLE:
                async for event in self.simple.run(
                    session,
                    workspace_id,
                    question,
                    prepared,
                    policy,
                    history=history,
                    summary_text=summary_text,
                    facts=facts,
                    span=ctx.span,
                ):
                    if event.name == "done":
                        event = Event("done", self._finished(event.data, agent_info, run_id))
                        await self._finish(run_id, "done", event.data, decision.route.value)
                    yield event
                return
            else:
                async for event in self._agent(
                    ctx, decision, prepared, policy, run_id, steps, agent_info
                ):
                    yield event
                return
        except ProviderError as exc:
            await self._finish(run_id, "failed", error=str(exc))
            yield Event(
                "error",
                {
                    "code": "provider_error",
                    "message": str(exc),
                    "provider": exc.provider,
                    "status": exc.status,
                },
            )
            return
        done = self._finished(done, agent_info, run_id)
        await self._finish(run_id, "done", done, decision.route.value)
        for piece in split_answer(done["answer"]):
            yield Event("token", {"text": piece})
        yield Event("done", done)

    # -- strategies ---------------------------------------------------------------------------

    async def _direct(self, ctx, question: str) -> dict:
        """Small talk: a canned reply when the rules recognise it, else a short model reply that
        makes no claims about the documents."""
        text = template_reply(question)
        if text is None:
            response = await self._providers.llm.complete(
                [ChatMessage("user", prompts.get("chitchat").render(question=ctx.asked))],
                temperature=0.4,
                max_tokens=150,
            )
            text = " ".join(response.text.split()) or REPLIES["greeting"]
        done = self.simple._refusal(ctx.base, text, ctx.started, "chitchat")
        done["refused"] = False
        done["confidence"] = confidence_dict(
            conf.Confidence(1.0, "high", {}, ["small talk: no documents were needed"])
        )
        return done

    async def _agent(self, ctx, decision, prepared, policy, run_id, steps, agent_info):
        queue: asyncio.Queue[Event | None] = asyncio.Queue()
        sessionmaker = self._sessionmaker

        async def persist(step: Step) -> None:
            steps.append(step)
            if run_id is not None and sessionmaker is not None:
                await runs.add_step(sessionmaker, run_id, step)

        def emit(event: Event) -> None:
            queue.put_nowait(event)

        runner = AgentRunner(
            providers=self._providers,
            blobs=self._blobs,
            settings=self._settings,
            ctx=ctx,
            route=decision,
            options=prepared.options.agent,
            registry=self._registry,
            permitted=ctx.policy.allowed_tools,
            emit=emit,
            on_step=persist,
            step_offset=1,
        )
        task = asyncio.create_task(runner.run())
        task.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (event := await queue.get()) is not None:
                yield event
            result = task.result()
        except asyncio.CancelledError:
            task.cancel()
            raise
        except ProviderError as exc:
            await self._finish(run_id, "failed", error=str(exc))
            yield Event(
                "error",
                {
                    "code": "provider_error",
                    "message": str(exc),
                    "provider": exc.provider,
                    "status": exc.status,
                },
            )
            return
        except Exception as exc:  # an agent bug must end the run cleanly, not hang the stream
            log.exception("agent run failed")
            await self._finish(run_id, "failed", error=f"{type(exc).__name__}")
            yield Event(
                "error", {"code": "agent_failed", "message": "The agent failed unexpectedly"}
            )
            return
        done = self._finished(result.done, {**agent_info, **result.done["agent"]}, run_id)
        done["agent"]["steps"] = len(steps)
        await self._finish(run_id, "done", done, decision.route.value)
        for event in result.events:
            yield Event("done", done) if event.name == "done" else event

    # -- bookkeeping --------------------------------------------------------------------------

    def _finished(self, done: dict, agent_info: dict, run_id: uuid.UUID | None) -> dict:
        done = dict(done)
        done["agent"] = {**agent_info, **done.get("agent", {})}
        done["run_id"] = str(run_id) if run_id else None
        return done

    async def _start(self, workspace_id, user_id, question, prepared) -> uuid.UUID | None:
        if self._sessionmaker is None:
            return None
        return await runs.create_run(
            self._sessionmaker,
            workspace_id=workspace_id,
            user_id=user_id,
            kind="agent",
            question=question,
            options={
                "strategy": prepared.options.strategy,
                "agent": prepared.options.agent.model_dump(),
            },
        )

    async def _finish(self, run_id, status, result=None, route=None, error=None) -> None:
        if run_id is None or self._sessionmaker is None:
            return
        stored = None
        if result is not None:
            stored = {
                **result,
                "sources": [
                    {k: v for k, v in s.items() if k != "text"} for s in result.get("sources", [])
                ],
            }
        await runs.finish_run(
            self._sessionmaker,
            run_id,
            status=status,
            result=stored,
            error=error,
            route=route,
            usage=(result or {}).get("usage"),
        )
