"""Persisting agent runs and their steps (Phase 5.10).

A run is created when it starts (so it can be watched while it works) and finished when it ends.
Steps are written as they happen, each in its own short transaction, because a long research run
should show progress in the database as it goes, and a crash should leave the steps taken so far.
`interrupt_running` marks runs a restart left behind as failed rather than running forever.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.recorder import Step
from app.db.models import AgentRun, AgentStep

TERMINAL = ("done", "failed", "cancelled")


def _now() -> datetime:
    return datetime.now(UTC)


async def create_run(
    sessionmaker: async_sessionmaker[AsyncSession],
    *,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID | None,
    kind: str,
    question: str,
    options: dict[str, Any],
    status: str = "running",
) -> uuid.UUID:
    run = AgentRun(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        user_id=user_id,
        kind=kind,
        question=question,
        status=status,
        progress=0,
        options=options,
        usage={},
        created_at=_now(),
        started_at=_now() if status == "running" else None,
    )
    async with sessionmaker() as session:
        session.add(run)
        await session.commit()
    return run.id


async def add_step(
    sessionmaker: async_sessionmaker[AsyncSession], run_id: uuid.UUID, step: Step
) -> None:
    async with sessionmaker() as session:
        session.add(
            AgentStep(
                id=uuid.uuid4(),
                run_id=run_id,
                seq=step.seq,
                kind=step.kind,
                summary=step.summary,
                tool=step.tool,
                input=step.input,
                result_size=step.result_size,
                latency_ms=step.latency_ms,
                tokens=step.tokens,
                data=step.data,
                created_at=_now(),
            )
        )
        await session.commit()


async def set_progress(
    sessionmaker: async_sessionmaker[AsyncSession], run_id: uuid.UUID, progress: int
) -> None:
    async with sessionmaker() as session:
        await session.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.status == "running")
            .values(progress=max(0, min(progress, 99)))
        )
        await session.commit()


async def finish_run(
    sessionmaker: async_sessionmaker[AsyncSession],
    run_id: uuid.UUID,
    *,
    status: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    route: str | None = None,
    usage: dict[str, Any] | None = None,
) -> None:
    async with sessionmaker() as session:
        run = await session.get(AgentRun, run_id)
        if run is None or run.status in TERMINAL:  # deleted meanwhile, or cancelled already
            return
        run.status, run.result, run.error = status, result, error
        run.progress = 100 if status == "done" else run.progress
        run.route = route or run.route
        run.usage = usage or run.usage
        run.finished_at = _now()
        await session.commit()


async def interrupt_running(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    """After a restart: runs still marked running lost their worker and will never finish."""
    async with sessionmaker() as session:
        rows = await session.execute(select(AgentRun).where(AgentRun.status == "running"))
        runs = list(rows.scalars())
        for run in runs:
            run.status, run.error, run.finished_at = "failed", "Interrupted by a restart", _now()
        await session.commit()
        return len(runs)
