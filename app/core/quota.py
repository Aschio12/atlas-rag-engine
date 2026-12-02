"""Quotas and usage counting (Phase 10.2).

Requests are counted per workspace, day (UTC) and kind: `question`, `search`, `upload`. Document
and storage quotas are checked against what is stored now.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.errors import QuotaExceeded
from app.db.models import Collection, Document, UsageCounter

KINDS = ("question", "search", "upload")


def today() -> date:
    return datetime.now(UTC).date()


async def count_today(session: AsyncSession, workspace_id: uuid.UUID, kind: str) -> int:
    found = await session.execute(
        select(UsageCounter.count).where(
            UsageCounter.workspace_id == workspace_id,
            UsageCounter.day == today(),
            UsageCounter.kind == kind,
        )
    )
    return found.scalar_one_or_none() or 0


async def record(session: AsyncSession, workspace_id: uuid.UUID, kind: str) -> None:
    where = (
        UsageCounter.workspace_id == workspace_id,
        UsageCounter.day == today(),
        UsageCounter.kind == kind,
    )
    bump = update(UsageCounter).where(*where).values(count=UsageCounter.count + 1)
    if (await session.execute(bump)).rowcount:
        await session.commit()
        return
    session.add(UsageCounter(workspace_id=workspace_id, day=today(), kind=kind, count=1))
    try:
        await session.commit()
    except IntegrityError:  # another request made today's row first
        await session.rollback()
        await session.execute(bump)
        await session.commit()


async def spend(
    sessionmaker: async_sessionmaker[AsyncSession],
    settings: Settings,
    workspace_id: uuid.UUID,
    kind: str,
) -> None:
    """Refuse if today's quota is used up, otherwise count one more."""
    async with sessionmaker() as session:
        limit = settings.quota_questions_per_day
        if kind == "question" and limit:
            if await count_today(session, workspace_id, kind) >= limit:
                raise QuotaExceeded(f"This workspace has used its {limit} questions for today")
        await record(session, workspace_id, kind)


async def stored(session: AsyncSession, workspace_id: uuid.UUID) -> tuple[int, int]:
    """(documents, bytes) the workspace holds now."""
    row = (
        await session.execute(
            select(func.count(Document.id), func.coalesce(func.sum(Document.size_bytes), 0))
            .join(Collection, Collection.id == Document.collection_id)
            .where(Collection.workspace_id == workspace_id)
        )
    ).one()
    return int(row[0]), int(row[1])


async def check_documents(
    session: AsyncSession, settings: Settings, workspace_id: uuid.UUID, adding_bytes: int
) -> None:
    if not (settings.quota_documents or settings.quota_storage_mb):
        return
    documents, size = await stored(session, workspace_id)
    if settings.quota_documents and documents >= settings.quota_documents:
        raise QuotaExceeded(
            f"This workspace is at its limit of {settings.quota_documents} documents"
        )
    if settings.quota_storage_mb and size + adding_bytes > settings.quota_storage_mb * 1024 * 1024:
        raise QuotaExceeded(
            f"This would pass the workspace's {settings.quota_storage_mb} MB of storage"
        )
