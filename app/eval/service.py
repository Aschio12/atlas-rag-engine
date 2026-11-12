"""Evaluations stored in the database (Phase 6.4): golden sets and runs of a workspace.

`start_run` records a run; `execute_run` does it: loads the golden set, evaluates the workspace's
collections with the configuration, and writes the progress, the metrics and the full report back
to the `eval_runs` row. The API runs it in the background; `atlas eval run --workspace` awaits it.
A run is always left in a final state: completed, or failed with a short reason.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models import Collection, EvalRun, EvalStatus, GoldenItem, GoldenSet, Workspace
from app.eval import golden
from app.eval.config import EvalConfig
from app.eval.golden import EvalItem
from app.eval.runner import EvalEnv, evaluate
from app.generate.policy import WorkspacePolicy
from app.providers.registry import Providers
from app.storage import BlobStore


def _now() -> datetime:
    return datetime.now(UTC)


def to_item(row: GoldenItem) -> EvalItem:
    return golden.parse_item(
        {
            "id": row.ref,
            "question": row.question,
            "evidence": row.evidence,
            "answerable": row.answerable,
            "reference": row.reference,
            "tag": row.tag,
            "source": row.source,
            "reviewed": row.reviewed,
            "smoke": row.smoke,
        }
    )


def row_from_item(
    set_id: uuid.UUID, item: EvalItem, message_id: uuid.UUID | None = None
) -> GoldenItem:
    return GoldenItem(
        id=uuid.uuid4(),
        set_id=set_id,
        ref=item.id,
        question=item.question,
        evidence=[{"document": e.document, "contains": e.contains} for e in item.evidence],
        answerable=item.answerable,
        reference=item.reference,
        tag=item.tag,
        source=item.source,
        reviewed=item.reviewed,
        smoke=item.smoke,
        message_id=message_id,
        created_at=_now(),
        updated_at=_now(),
    )


async def add_items(
    session: AsyncSession, golden_set: GoldenSet, items: list[EvalItem], *, replace: bool = False
) -> int:
    """Add questions to a set. Existing ids are an error, unless `replace` clears the set first."""
    if replace:
        await session.execute(delete(GoldenItem).where(GoldenItem.set_id == golden_set.id))
    else:
        taken = set(
            (
                await session.execute(
                    select(GoldenItem.ref).where(GoldenItem.set_id == golden_set.id)
                )
            ).scalars()
        )
        clash = sorted(taken & {i.id for i in items})
        if clash:
            raise ValueError(f"the set already has questions with the ids {', '.join(clash[:5])}")
    session.add_all([row_from_item(golden_set.id, i) for i in items])
    golden_set.updated_at = _now()
    await session.flush()
    return len(items)


async def load_items(session: AsyncSession, set_id: uuid.UUID) -> list[EvalItem]:
    rows = await session.execute(
        select(GoldenItem).where(GoldenItem.set_id == set_id).order_by(GoldenItem.ref)
    )
    return [to_item(r) for r in rows.scalars()]


async def start_run(
    sessionmaker: async_sessionmaker[AsyncSession],
    *,
    workspace_id: uuid.UUID,
    golden_set: GoldenSet,
    config: EvalConfig,
    created_by: uuid.UUID | None,
    options: dict[str, Any],
) -> uuid.UUID:
    run = EvalRun(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        suite=golden_set.name,
        golden_set_id=golden_set.id,
        created_by=created_by,
        config={"config": config.describe(), "options": options},
        metrics={},
        status=EvalStatus.RUNNING,
        progress=0,
        created_at=_now(),
        updated_at=_now(),
    )
    async with sessionmaker() as session:
        session.add(run)
        await session.commit()
    return run.id


async def _update(
    sessionmaker: async_sessionmaker[AsyncSession], run_id: uuid.UUID, **values
) -> None:
    async with sessionmaker() as session:
        await session.execute(
            update(EvalRun).where(EvalRun.id == run_id).values(updated_at=_now(), **values)
        )
        await session.commit()


async def fail_run(
    sessionmaker: async_sessionmaker[AsyncSession], run_id: uuid.UUID, error: str
) -> None:
    await _update(
        sessionmaker, run_id, status=EvalStatus.FAILED, error=error[:500], finished_at=_now()
    )


async def interrupt_running(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    """After a restart: evaluations still marked running lost their task."""
    async with sessionmaker() as session:
        result = await session.execute(
            update(EvalRun)
            .where(EvalRun.status == EvalStatus.RUNNING)
            .values(
                status=EvalStatus.FAILED,
                error="The server restarted while this evaluation was running",
                finished_at=_now(),
                updated_at=_now(),
            )
        )
        await session.commit()
        return result.rowcount or 0


async def execute_run(
    sessionmaker: async_sessionmaker[AsyncSession],
    providers: Providers,
    blobs: BlobStore,
    settings: Settings,
    run_id: uuid.UUID,
) -> None:
    try:
        async with sessionmaker() as session:
            run = await session.get(EvalRun, run_id)
            if run is None:
                return
            options = (run.config or {}).get("options", {})
            config = EvalConfig.model_validate((run.config or {})["config"])
            golden_set = await session.get(GoldenSet, run.golden_set_id)
            workspace = await session.get(Workspace, run.workspace_id)
            if golden_set is None or workspace is None:
                raise ValueError("the golden set or the workspace no longer exists")
            items = golden.select(
                await load_items(session, golden_set.id),
                smoke=bool(options.get("smoke")),
                reviewed_only=bool(options.get("reviewed_only")),
            )
            wanted = options.get("collection_ids")
            query = select(Collection).where(Collection.workspace_id == run.workspace_id)
            if wanted:
                query = query.where(Collection.id.in_([uuid.UUID(c) for c in wanted]))
            collections = list((await session.execute(query)).scalars())
            if not collections:
                raise ValueError("there are no collections to evaluate")
            env = EvalEnv(
                session=session,
                providers=providers,
                blobs=blobs,
                settings=settings,
                workspace_id=run.workspace_id,
                collections=collections,
                policy=WorkspacePolicy(**(workspace.policy or {})),
            )

            async def progress(done: int, total: int) -> None:
                await _update(sessionmaker, run_id, progress=min(99, 100 * done // total))

            meta = {
                "suite": golden_set.name,
                "corpus": f"{len(collections)} collection(s) of the workspace",
                "subset": "smoke" if options.get("smoke") else "all questions",
                "golden": golden.summarise(items),
            }
            report = await evaluate(env, items, config, meta=meta, progress=progress)
        data = report.to_dict()
        await _update(
            sessionmaker,
            run_id,
            status=EvalStatus.COMPLETED,
            progress=100,
            metrics=data["metrics"],
            report=data,
            finished_at=_now(),
        )
    except Exception as exc:
        message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        await fail_run(sessionmaker, run_id, message or "the evaluation failed")
