"""The background run manager: tasks that always end in a terminal state."""

import asyncio
import uuid

from sqlalchemy import select

from app.agents import runs
from app.agents.manager import RunManager
from app.db.models import AgentRun


async def make_run(app, space):
    return await runs.create_run(
        app.state.sessionmaker,
        workspace_id=uuid.UUID(space["ws"]),
        user_id=None,
        kind="research",
        question="q",
        options={},
    )


async def state(app, run_id):
    async with app.state.sessionmaker() as s:
        row = (await s.execute(select(AgentRun).where(AgentRun.id == run_id))).scalar_one()
        return row.status, row.error


async def test_a_job_runs_in_the_background_and_can_be_waited_for(app, space):
    manager = RunManager(app.state.sessionmaker)
    run_id = await make_run(app, space)
    done = asyncio.Event()

    async def job():
        await asyncio.sleep(0.01)
        done.set()

    manager.start(run_id, job)
    assert manager.is_running(run_id) and not done.is_set()
    await manager.wait(run_id)
    assert done.is_set() and not manager.is_running(run_id)


async def test_a_job_that_raises_leaves_a_failed_run_with_a_generic_message(app, space):
    manager = RunManager(app.state.sessionmaker)
    run_id = await make_run(app, space)

    async def job():
        raise ValueError("internal secret")

    manager.start(run_id, job)
    await manager.wait()
    status, error = await state(app, run_id)
    assert status == "failed" and "secret" not in error and "ValueError" in error


async def test_a_job_that_finishes_its_run_itself_is_left_alone(app, space):
    manager = RunManager(app.state.sessionmaker)
    run_id = await make_run(app, space)

    async def job():
        await runs.finish_run(app.state.sessionmaker, run_id, status="done", result={"ok": 1})

    manager.start(run_id, job)
    await manager.wait()
    assert (await state(app, run_id))[0] == "done"


async def test_cancelling_stops_the_job_and_marks_the_run_cancelled(app, space):
    manager = RunManager(app.state.sessionmaker)
    run_id = await make_run(app, space)
    started = asyncio.Event()

    async def job():
        started.set()
        await asyncio.sleep(60)

    manager.start(run_id, job)
    await started.wait()
    assert await manager.cancel(run_id) is True
    assert (await state(app, run_id))[0] == "cancelled" and not manager.is_running(run_id)
    assert await manager.cancel(run_id) is False  # nothing left to cancel
    assert await manager.cancel(uuid.uuid4()) is False


async def test_a_cancelled_run_keeps_its_cancelled_status_if_the_job_reports_late(app, space):
    run_id = await make_run(app, space)
    await runs.finish_run(app.state.sessionmaker, run_id, status="cancelled", error="Cancelled")
    await runs.finish_run(app.state.sessionmaker, run_id, status="done", result={})
    assert (await state(app, run_id))[0] == "cancelled"


async def test_only_a_few_jobs_run_at_once(app, space):
    manager = RunManager(app.state.sessionmaker, max_concurrent=2)
    running, peak = 0, 0

    async def job():
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        running -= 1

    for _ in range(5):
        manager.start(await make_run(app, space), job)
    await manager.wait()
    assert peak == 2


async def test_shutdown_cancels_everything_that_is_running(app, space):
    manager = RunManager(app.state.sessionmaker)
    ids = [await make_run(app, space) for _ in range(2)]
    for run_id in ids:
        manager.start(run_id, lambda: asyncio.sleep(60))
    await asyncio.sleep(0)
    await manager.shutdown()
    assert [(await state(app, i))[0] for i in ids] == ["cancelled", "cancelled"]


async def test_progress_only_moves_while_a_run_is_running_and_stays_below_100(app, space):
    run_id = await make_run(app, space)
    await runs.set_progress(app.state.sessionmaker, run_id, 40)
    assert (await runs.set_progress(app.state.sessionmaker, run_id, 250)) is None
    async with app.state.sessionmaker() as s:
        assert (await s.get(AgentRun, run_id)).progress == 99
    await runs.finish_run(app.state.sessionmaker, run_id, status="done")
    await runs.set_progress(app.state.sessionmaker, run_id, 10)
    async with app.state.sessionmaker() as s:
        assert (await s.get(AgentRun, run_id)).progress == 100
