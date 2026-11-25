"""The scheduler and the queue (Phase 9.4).

Every firing, whatever caused it, becomes a `queued` row in `automation_runs`; this loop claims
rows and runs them. Both steps that could happen twice with several processes are conditional
updates: moving a schedule to its next time, and taking a queued run. A schedule that was missed
while the server was down fires once, not once per missed time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, select, update

from app.automations.actions import ActionError, perform
from app.automations.schedule import next_after, parse_cron
from app.db.models import Automation, AutomationRun, Document, IngestJob, JobState

if TYPE_CHECKING:
    from fastapi import FastAPI

log = logging.getLogger("atlas.automations")

KEEP_RUNS = 50
MAX_CONCURRENT = 2
MAX_BATCH_DOCUMENTS = 50


def now() -> datetime:
    return datetime.now(UTC)


def next_run(trigger: dict[str, Any], after: datetime) -> datetime:
    return next_after(parse_cron(trigger["cron"]), after, trigger.get("timezone", "UTC"))


class AutomationRunner:
    def __init__(self, app: FastAPI):
        self.app = app
        self._tasks: dict[uuid.UUID, asyncio.Task] = {}
        self._loop_task: asyncio.Task | None = None
        self._wake = asyncio.Event()

    @property
    def sessionmaker(self):
        return self.app.state.sessionmaker

    # -- lifecycle ----------------------------------------------------------------------------

    def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._loop(), name="atlas-automations")

    async def stop(self) -> None:
        for task in [self._loop_task, *self._tasks.values()]:
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._loop_task = None

    async def wait(self) -> None:
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def recover(self) -> int:
        """At start-up: a run that was `running` when the process died did not finish. It is not
        retried: it may already have posted its message."""
        async with self.sessionmaker() as s:
            res = await s.execute(
                update(AutomationRun)
                .where(AutomationRun.status == "running")
                .values(status="failed", error="Interrupted by a restart", finished_at=now())
            )
            await s.commit()
        return res.rowcount or 0

    async def _loop(self) -> None:
        log.info("automation scheduler started")
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("automation tick failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._wake.wait(), timeout=self.app.state.settings.automation_poll_s
                )
            self._wake.clear()

    async def tick(self, at: datetime | None = None) -> int:
        at = at or now()
        await self.schedule_due(at)
        return await self.start_queued(at)

    # -- putting work on the queue ------------------------------------------------------------

    async def enqueue(
        self,
        automation_id: uuid.UUID,
        trigger: str,
        detail: dict[str, Any] | None = None,
        *,
        delay_s: float = 0.0,
    ) -> uuid.UUID:
        run = AutomationRun(
            id=uuid.uuid4(),
            automation_id=automation_id,
            trigger=trigger,
            status="queued",
            detail=detail or {},
            created_at=now(),
            run_after=now() + timedelta(seconds=delay_s),
        )
        async with self.sessionmaker() as s:
            s.add(run)
            await s.commit()
        self._wake.set()
        return run.id

    async def schedule_due(self, at: datetime) -> int:
        async with self.sessionmaker() as s:
            due = (
                await s.execute(
                    select(Automation.id, Automation.trigger, Automation.next_run_at).where(
                        Automation.enabled.is_(True),
                        Automation.trigger_type == "schedule",
                        Automation.next_run_at <= at,
                    )
                )
            ).all()
        queued = 0
        for automation_id, trigger, was in due:
            try:
                following = next_run(trigger, at)
            except (KeyError, ValueError):
                following = None  # a schedule that cannot be read stops, rather than spinning
            async with self.sessionmaker() as s:
                moved = await s.execute(
                    update(Automation)
                    .where(Automation.id == automation_id, Automation.next_run_at == was)
                    .values(next_run_at=following)
                )
                await s.commit()
            if moved.rowcount:
                await self.enqueue(automation_id, "schedule")
                queued += 1
        return queued

    async def on_document_ready(self, document_id: uuid.UUID) -> None:
        """Called after a document is ingested. Only its first successful ingest counts, so
        re-indexing and connector updates do not announce old documents again. Documents that
        arrive close together join the same waiting run."""
        async with self.sessionmaker() as s:
            done = (
                await s.execute(
                    select(IngestJob.id).where(
                        IngestJob.document_id == document_id, IngestJob.state == JobState.DONE
                    )
                )
            ).all()
            document = await s.get(Document, document_id)
            if document is None or len(done) > 1:
                return
            await s.refresh(document, ["collection"])
            collection_id = str(document.collection_id)
            title = document.title
            watching = (
                await s.execute(
                    select(Automation).where(
                        Automation.workspace_id == document.collection.workspace_id,
                        Automation.enabled.is_(True),
                        Automation.trigger_type == "new_document",
                    )
                )
            ).scalars()
            wanted = [
                a.id for a in watching if a.trigger.get("collection_id") in (None, collection_id)
            ]
        entry = {"id": str(document_id), "title": title}
        for automation_id in wanted:
            async with self.sessionmaker() as s:
                waiting = (
                    await s.execute(
                        select(AutomationRun).where(
                            AutomationRun.automation_id == automation_id,
                            AutomationRun.status == "queued",
                            AutomationRun.trigger == "new_document",
                        )
                    )
                ).scalars()
                run = next(iter(waiting), None)
                if run and len(run.detail.get("documents", [])) < MAX_BATCH_DOCUMENTS:
                    documents = [*run.detail.get("documents", []), entry]
                    joined = await s.execute(
                        update(AutomationRun)
                        .where(AutomationRun.id == run.id, AutomationRun.status == "queued")
                        .values(detail={"documents": documents})
                    )
                    await s.commit()
                    if joined.rowcount:
                        continue
            await self.enqueue(
                automation_id,
                "new_document",
                {"documents": [entry]},
                delay_s=self.app.state.settings.automation_document_delay_s,
            )

    # -- doing the work -----------------------------------------------------------------------

    async def start_queued(self, at: datetime) -> int:
        self._tasks = {k: t for k, t in self._tasks.items() if not t.done()}
        async with self.sessionmaker() as s:
            busy = set(
                (
                    await s.execute(
                        select(AutomationRun.automation_id).where(AutomationRun.status == "running")
                    )
                ).scalars()
            )
            waiting = (
                await s.execute(
                    select(AutomationRun.id, AutomationRun.automation_id)
                    .where(AutomationRun.status == "queued", AutomationRun.run_after <= at)
                    .order_by(AutomationRun.created_at, AutomationRun.id)
                    .limit(20)
                )
            ).all()
        started = 0
        for run_id, automation_id in waiting:
            if len(self._tasks) >= MAX_CONCURRENT:
                break
            if automation_id in busy:  # one run of an automation at a time
                continue
            async with self.sessionmaker() as s:
                claimed = await s.execute(
                    update(AutomationRun)
                    .where(AutomationRun.id == run_id, AutomationRun.status == "queued")
                    .values(status="running", started_at=now())
                )
                await s.commit()
            if claimed.rowcount:
                busy.add(automation_id)
                self._tasks[run_id] = asyncio.create_task(self._execute(run_id))
                started += 1
        return started

    async def _execute(self, run_id: uuid.UUID) -> None:
        status, result, error = "done", None, None
        automation_id = None
        try:
            async with self.sessionmaker() as s:
                run = await s.get(AutomationRun, run_id)
                automation = await s.get(Automation, run.automation_id) if run else None
                if run is None or automation is None:
                    return
                automation_id, detail = automation.id, dict(run.detail or {})
            result = await asyncio.wait_for(
                perform(self.app, automation, detail),
                timeout=self.app.state.settings.automation_timeout_s,
            )
        except ActionError as exc:
            status, error = "failed", str(exc)[:500]
        except TimeoutError:
            status, error = "failed", "The run took too long and was stopped"
        except asyncio.CancelledError:
            await self._finish(run_id, automation_id, "failed", None, "Cancelled")
            raise
        except Exception as exc:
            log.exception("automation run failed", extra={"run_id": str(run_id)})
            status, error = "failed", f"Unexpected error ({type(exc).__name__})"
        await self._finish(run_id, automation_id, status, result, error)
        self._wake.set()

    async def _finish(self, run_id, automation_id, status, result, error) -> None:
        async with self.sessionmaker() as s:
            await s.execute(
                update(AutomationRun)
                .where(AutomationRun.id == run_id)
                .values(status=status, result=result, error=error, finished_at=now())
            )
            if automation_id is not None:
                await s.execute(
                    update(Automation)
                    .where(Automation.id == automation_id)
                    .values(last_run_at=now(), last_status=status)
                )
                old = (
                    select(AutomationRun.id)
                    .where(
                        AutomationRun.automation_id == automation_id,
                        AutomationRun.status.in_(("done", "failed")),
                    )
                    .order_by(AutomationRun.created_at.desc(), AutomationRun.id)
                    .offset(KEEP_RUNS)
                )
                ids = list((await s.execute(old)).scalars())
                if ids:
                    await s.execute(delete(AutomationRun).where(AutomationRun.id.in_(ids)))
            await s.commit()
