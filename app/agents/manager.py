"""Running long jobs (research, teams) in the background (Phase 5.9).

A run is a task in this process with its state in the database: the request that starts it returns
at once with the run's id, and the run's steps, progress and result are read from the database (or
streamed by polling it), so a client can disconnect and come back. Tasks are tracked so a run can be
cancelled, awaited (tests, shutdown) and never outlive the application; runs a restart interrupted
are marked failed at start-up (`runs.interrupt_running`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents import runs

log = logging.getLogger("atlas.runs")


class RunManager:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession], max_concurrent: int = 3):
        self._sessionmaker = sessionmaker
        self._tasks: dict[uuid.UUID, asyncio.Task] = {}
        self._slots = asyncio.Semaphore(max_concurrent)

    def is_running(self, run_id: uuid.UUID) -> bool:
        task = self._tasks.get(run_id)
        return task is not None and not task.done()

    def start(self, run_id: uuid.UUID, job: Callable[[], Awaitable[None]]) -> None:
        """Run `job` in the background. It reports its own result; this only makes sure that
        whatever happens, the run ends in a terminal state."""

        async def wrapper() -> None:
            try:
                async with self._slots:
                    await job()
            except asyncio.CancelledError:
                await runs.finish_run(
                    self._sessionmaker, run_id, status="cancelled", error="Cancelled"
                )
                raise
            except Exception as exc:
                log.exception("run failed", extra={"run_id": str(run_id)})
                await runs.finish_run(
                    self._sessionmaker,
                    run_id,
                    status="failed",
                    error=f"{type(exc).__name__}: the run failed",
                )

        self._tasks[run_id] = asyncio.create_task(wrapper(), name=f"run-{run_id}")

    async def cancel(self, run_id: uuid.UUID) -> bool:
        task = self._tasks.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return True

    async def wait(self, run_id: uuid.UUID | None = None) -> None:
        tasks = [self._tasks[run_id]] if run_id else list(self._tasks.values())
        await asyncio.gather(*tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        for run_id in list(self._tasks):
            await self.cancel(run_id)
