"""Agent runs, deep research and teams (Phases 5.8 to 5.10).

* `/runs`: every agent, research or team run with its steps (the timeline), live over SSE.
* `/research`: start a deep research job (a cited report); returns at once with a run id.
* `/teams`: configure teams in YAML and run them on a task.

Runs belong to whoever started them; admins can see everyone's.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents import runs
from app.agents.recorder import Recorder
from app.agents.research import ResearchOptions, run_research
from app.agents.teams import TEMPLATE, TeamConfig, parse_team, run_team
from app.agents.tools import ToolRegistry
from app.api.answer import SSE_HEADERS, policy_of
from app.api.memory import load_facts
from app.core.auth import ROLE_RANK, MemberAccess, ViewerAccess, WorkspaceAccess
from app.core.deps import SessionDep, SettingsDep
from app.core.errors import BadRequest, Conflict, NotFound
from app.core.limits import limited
from app.db.models import AgentRun, AgentStep, AgentTeam, Role
from app.generate.memory import facts_for_prompt
from app.generate.options import AnswerOptions
from app.generate.policy import InjectionMode, PiiMode
from app.generate.service import AnswerService
from app.providers.errors import ProviderError
from app.retrieve.filters import MAX_CONDITIONS, MetadataFilter

router = APIRouter(tags=["agents"])
Task = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
MAX_STREAM_S = 1800
HEARTBEAT_S = 15.0


def registry_of(request: Request) -> ToolRegistry:
    return getattr(request.app.state, "tool_registry", None) or ToolRegistry()


# ---- runs -----------------------------------------------------------------------------------


class StepOut(BaseModel):
    seq: int
    kind: str
    summary: str
    tool: str | None
    input: dict[str, Any]
    result_size: int
    latency_ms: float
    tokens: dict[str, Any]
    data: dict[str, Any]
    created_at: datetime


class RunBrief(BaseModel):
    id: uuid.UUID
    kind: str
    question: str
    status: str
    progress: int
    route: str | None
    error: str | None
    usage: dict[str, Any]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class RunOut(RunBrief):
    options: dict[str, Any]
    result: dict[str, Any] | None
    steps: list[StepOut]


class RunList(BaseModel):
    items: list[RunBrief]
    total: int


def _visible(access: WorkspaceAccess):
    where = [AgentRun.workspace_id == access.workspace.id]
    if ROLE_RANK[access.role] < ROLE_RANK[Role.ADMIN]:
        where.append(AgentRun.user_id == access.user.id)
    return where


async def _run(session: AsyncSession, access: WorkspaceAccess, run_id: uuid.UUID) -> AgentRun:
    row = (
        await session.execute(select(AgentRun).where(*_visible(access), AgentRun.id == run_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFound("Run not found")  # also for other people's runs
    return row


def _brief(r: AgentRun) -> RunBrief:
    return RunBrief.model_validate(r, from_attributes=True)


async def _steps(session: AsyncSession, run_id: uuid.UUID, after: int = 0) -> list[AgentStep]:
    rows = await session.execute(
        select(AgentStep)
        .where(AgentStep.run_id == run_id, AgentStep.seq > after)
        .order_by(AgentStep.seq)
    )
    return list(rows.scalars())


@router.get("/workspaces/{workspace_id}/runs", response_model=RunList)
async def list_runs(
    access: ViewerAccess,
    session: SessionDep,
    kind: str | None = None,
    status: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Agent, research and team runs, newest first (yours; admins see everyone's)."""
    where = _visible(access)
    if kind:
        where.append(AgentRun.kind == kind)
    if status:
        where.append(AgentRun.status == status)
    total = (
        await session.execute(select(func.count()).select_from(AgentRun).where(*where))
    ).scalar_one()
    rows = (
        await session.execute(
            select(AgentRun)
            .where(*where)
            .order_by(AgentRun.created_at.desc(), AgentRun.id)
            .limit(limit)
            .offset(offset)
        )
    ).scalars()
    return RunList(items=[_brief(r) for r in rows], total=total)


@router.get("/workspaces/{workspace_id}/runs/{run_id}", response_model=RunOut)
async def get_run(run_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    """One run with its result and every step it took: the data behind the agent timeline."""
    run = await _run(session, access, run_id)
    steps = await _steps(session, run.id)
    return RunOut(
        **_brief(run).model_dump(),
        options=run.options,
        result=run.result,
        steps=[StepOut.model_validate(s, from_attributes=True) for s in steps],
    )


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.get("/workspaces/{workspace_id}/runs/{run_id}/events", response_class=StreamingResponse)
async def run_events(
    run_id: uuid.UUID, access: ViewerAccess, request: Request, session: SessionDep
):
    """Server-sent events for a run: every step so far, then new steps as they happen (`step`),
    progress changes (`progress`) and finally `done`, `failed` or `cancelled` with the run. Works
    for finished runs too (it replays them), so a client can reconnect at any time."""
    run = await _run(session, access, run_id)
    sessionmaker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    poll = request.app.state.settings.sse_poll_s
    workspace_id = access.workspace.id
    first_id = run.id

    async def stream() -> AsyncIterator[str]:
        seen, last_progress, started, quiet = 0, -1, time.monotonic(), 0.0
        while True:
            async with sessionmaker() as s:
                current = (
                    await s.execute(
                        select(AgentRun).where(
                            AgentRun.id == first_id, AgentRun.workspace_id == workspace_id
                        )
                    )
                ).scalar_one_or_none()
                if current is None:
                    yield sse("gone", {"id": str(first_id)})
                    return
                fresh = await _steps(s, first_id, seen)
                brief = _brief(current).model_dump(mode="json")
                result = current.result
                status = current.status
            for step in fresh:
                seen = step.seq
                yield sse(
                    "step",
                    StepOut.model_validate(step, from_attributes=True).model_dump(mode="json"),
                )
                quiet = 0.0
            if current.progress != last_progress:
                last_progress = current.progress
                yield sse("progress", {"progress": last_progress, "status": status})
                quiet = 0.0
            if status in runs.TERMINAL and not fresh:
                yield sse(status, {**brief, "result": result})
                return
            if time.monotonic() - started > MAX_STREAM_S:
                yield sse("timeout", {"id": str(first_id)})
                return
            await asyncio.sleep(poll)
            quiet += poll
            if quiet >= HEARTBEAT_S:
                yield ": ping\n\n"
                quiet = 0.0

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/workspaces/{workspace_id}/runs/{run_id}/cancel", response_model=RunBrief)
async def cancel_run(
    run_id: uuid.UUID, access: MemberAccess, request: Request, session: SessionDep
):
    """Stop a run that is still working. A finished run is left as it is."""
    run = await _run(session, access, run_id)
    await request.app.state.run_manager.cancel(run.id)
    await session.refresh(run)
    return _brief(run)


@router.delete("/workspaces/{workspace_id}/runs/{run_id}", status_code=204)
async def delete_run(
    run_id: uuid.UUID, access: ViewerAccess, request: Request, session: SessionDep
):
    run = await _run(session, access, run_id)
    await request.app.state.run_manager.cancel(run.id)
    await session.delete(run)
    await session.commit()
    return Response(status_code=204)


# ---- starting background jobs -----------------------------------------------------------------


class JobScope(BaseModel):
    collection_ids: list[uuid.UUID] | None = Field(None, max_length=50)
    filters: list[MetadataFilter] = Field(default_factory=list, max_length=MAX_CONDITIONS)
    pii: PiiMode | None = None
    injection: InjectionMode | None = None
    abstain_below: float | None = Field(None, ge=0, le=1)

    def answer_options(self) -> AnswerOptions:
        return AnswerOptions(**self.model_dump())


class Started(BaseModel):
    run_id: uuid.UUID
    status: str
    events: str = Field(description="Where to follow it live (server-sent events)")


async def _prepare_job(
    request: Request, access: WorkspaceAccess, session: AsyncSession, settings, scope: JobScope
):
    policy = policy_of(access.workspace)
    options = scope.answer_options()
    simple = AnswerService(request.app.state.providers, request.app.state.blobs, settings)
    prepared = await simple.prepare(session, access.workspace.id, options, policy)
    facts = facts_for_prompt(
        await load_facts(session, access.workspace.id), settings.memory_max_facts
    )
    return simple, policy, options, prepared, facts


class ResearchRequest(JobScope):
    question: Task
    research: ResearchOptions = Field(default_factory=ResearchOptions)


@router.post(
    "/workspaces/{workspace_id}/research",
    status_code=202,
    response_model=Started,
    dependencies=[Depends(limited("question", MemberAccess))],
)
async def start_research(
    body: ResearchRequest,
    access: MemberAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    """Start a deep research job: the question is split into sub-questions, each is searched in
    parallel, and the findings are written up as a Markdown report with validated citations.
    Returns at once; follow it at `events` or read `GET .../runs/{run_id}` when it is done."""
    simple, policy, options, prepared, facts = await _prepare_job(
        request, access, session, settings, body
    )
    sessionmaker = request.app.state.sessionmaker
    registry = registry_of(request)
    run_id = await runs.create_run(
        sessionmaker,
        workspace_id=access.workspace.id,
        user_id=access.user.id,
        kind="research",
        question=body.question,
        options=body.research.model_dump(),
    )
    workspace_id = access.workspace.id

    async def job() -> None:
        recorder = Recorder(on_step=lambda step: runs.add_step(sessionmaker, run_id, step))

        async def progress(value: int) -> None:
            await runs.set_progress(sessionmaker, run_id, value)

        async with sessionmaker() as own:
            ready = await simple.prepare(own, workspace_id, options, policy)
            try:
                result = await run_research(
                    service=simple,
                    providers=request.app.state.providers,
                    blobs=request.app.state.blobs,
                    settings=settings,
                    registry=registry,
                    session=own,
                    workspace_id=workspace_id,
                    question=body.question,
                    prepared=ready,
                    policy=policy,
                    facts=facts,
                    opts=body.research,
                    recorder=recorder,
                    progress=progress,
                    permitted=policy.allowed_tools,
                )
            except ProviderError as exc:
                await runs.finish_run(sessionmaker, run_id, status="failed", error=str(exc))
                return
        stored = {
            **result,
            "sources": [
                {k: v for k, v in s.items() if k != "text"} for s in result.get("sources", [])
            ],
        }
        await runs.finish_run(
            sessionmaker,
            run_id,
            status="done",
            result=stored,
            route="research",
            usage=result.get("usage"),
        )

    request.app.state.run_manager.start(run_id, job)
    return Started(
        run_id=run_id,
        status="running",
        events=f"/v1/workspaces/{access.workspace.id}/runs/{run_id}/events",
    )


# ---- teams ------------------------------------------------------------------------------------


class TeamBody(BaseModel):
    yaml: str = Field(min_length=1, max_length=40_000, description="The team, written in YAML")


class TeamBrief(BaseModel):
    id: uuid.UUID
    name: str
    description: str
    roles: list[str]
    created_at: datetime
    updated_at: datetime


class TeamOut(TeamBrief):
    yaml: str
    config: dict[str, Any]


class TeamRun(JobScope):
    task: Task
    max_llm_calls: int = Field(40, ge=4, le=200)
    timeout_s: float = Field(240.0, ge=10, le=1800)


def _validate(request: Request, settings, source: str) -> TeamConfig:
    try:
        return parse_team(source, registry_of(request).names(settings))
    except ValueError as exc:
        raise BadRequest(f"Invalid team: {exc}") from None


def _team_out(t: AgentTeam) -> TeamOut:
    config = parse_team(t.config)
    return TeamOut(
        id=t.id,
        name=t.name,
        description=config.description,
        roles=[r.name for r in config.roles],
        created_at=t.created_at,
        updated_at=t.updated_at,
        yaml=t.config,
        config=config.model_dump(),
    )


async def _team(session: AsyncSession, workspace_id: uuid.UUID, team_id: uuid.UUID) -> AgentTeam:
    team = (
        await session.execute(
            select(AgentTeam).where(AgentTeam.id == team_id, AgentTeam.workspace_id == workspace_id)
        )
    ).scalar_one_or_none()
    if team is None:
        raise NotFound("Team not found")
    return team


@router.get("/workspaces/{workspace_id}/teams/template")
async def team_template(access: ViewerAccess):
    """An example team to start from."""
    return {"yaml": TEMPLATE}


@router.get("/workspaces/{workspace_id}/teams", response_model=list[TeamBrief])
async def list_teams(access: ViewerAccess, session: SessionDep):
    rows = (
        await session.execute(
            select(AgentTeam)
            .where(AgentTeam.workspace_id == access.workspace.id)
            .order_by(AgentTeam.name)
        )
    ).scalars()
    return [TeamBrief(**_team_out(t).model_dump(exclude={"yaml", "config"})) for t in rows]


@router.post("/workspaces/{workspace_id}/teams", status_code=201, response_model=TeamOut)
async def create_team(
    body: TeamBody,
    access: MemberAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    config = _validate(request, settings, body.yaml)
    team = AgentTeam(
        id=uuid.uuid4(),
        workspace_id=access.workspace.id,
        name=config.name,
        config=body.yaml,
        created_by=access.user.id,
    )
    session.add(team)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise Conflict(f"A team named {config.name!r} already exists") from None
    await session.refresh(team)
    return _team_out(team)


@router.get("/workspaces/{workspace_id}/teams/{team_id}", response_model=TeamOut)
async def get_team(team_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    return _team_out(await _team(session, access.workspace.id, team_id))


@router.put("/workspaces/{workspace_id}/teams/{team_id}", response_model=TeamOut)
async def update_team(
    team_id: uuid.UUID,
    body: TeamBody,
    access: MemberAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    config = _validate(request, settings, body.yaml)
    team = await _team(session, access.workspace.id, team_id)
    team.name, team.config = config.name, body.yaml
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise Conflict(f"A team named {config.name!r} already exists") from None
    await session.refresh(team)
    return _team_out(team)


@router.delete("/workspaces/{workspace_id}/teams/{team_id}", status_code=204)
async def delete_team(team_id: uuid.UUID, access: MemberAccess, session: SessionDep):
    await session.delete(await _team(session, access.workspace.id, team_id))
    await session.commit()
    return Response(status_code=204)


@router.post(
    "/workspaces/{workspace_id}/teams/{team_id}/run",
    status_code=202,
    response_model=Started,
    dependencies=[Depends(limited("question", MemberAccess))],
)
async def run_team_endpoint(
    team_id: uuid.UUID,
    body: TeamRun,
    access: MemberAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    """Run the team on a task. Returns at once; follow it live at `events`."""
    team = await _team(session, access.workspace.id, team_id)
    config = parse_team(team.config)
    simple, policy, options, prepared, facts = await _prepare_job(
        request, access, session, settings, body
    )
    sessionmaker = request.app.state.sessionmaker
    registry = registry_of(request)
    run_id = await runs.create_run(
        sessionmaker,
        workspace_id=access.workspace.id,
        user_id=access.user.id,
        kind="team",
        question=body.task,
        options={
            "team": config.name,
            "max_llm_calls": body.max_llm_calls,
            "timeout_s": body.timeout_s,
        },
    )
    workspace_id = access.workspace.id

    async def job() -> None:
        recorder = Recorder(on_step=lambda step: runs.add_step(sessionmaker, run_id, step))

        async def progress(value: int) -> None:
            await runs.set_progress(sessionmaker, run_id, value)

        async with sessionmaker() as own:
            ready = await simple.prepare(own, workspace_id, options, policy)
            try:
                result = await run_team(
                    config=config,
                    service=simple,
                    providers=request.app.state.providers,
                    blobs=request.app.state.blobs,
                    settings=settings,
                    registry=registry,
                    session=own,
                    workspace_id=workspace_id,
                    task=body.task,
                    prepared=ready,
                    policy=policy,
                    facts=facts,
                    recorder=recorder,
                    progress=progress,
                    max_llm_calls=body.max_llm_calls,
                    timeout_s=body.timeout_s,
                    permitted=policy.allowed_tools,
                )
            except ProviderError as exc:
                await runs.finish_run(sessionmaker, run_id, status="failed", error=str(exc))
                return
        stored = {
            **result,
            "sources": [
                {k: v for k, v in s.items() if k != "text"} for s in result.get("sources", [])
            ],
        }
        await runs.finish_run(
            sessionmaker,
            run_id,
            status="done",
            result=stored,
            route="team",
            usage=result.get("usage"),
        )

    request.app.state.run_manager.start(run_id, job)
    return Started(
        run_id=run_id,
        status="running",
        events=f"/v1/workspaces/{access.workspace.id}/runs/{run_id}/events",
    )
