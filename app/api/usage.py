"""What a workspace has used, and its limits (Phase 10.2): the usage page."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel
from sqlalchemy import select

from app.core import quota
from app.core.auth import ViewerAccess
from app.core.deps import SessionDep, SettingsDep
from app.db.models import UsageCounter

router = APIRouter(prefix="/workspaces/{workspace_id}/usage", tags=["usage"])


class Limits(BaseModel):
    """0 means no limit."""

    rate_per_minute: int
    documents: int
    storage_mb: int
    questions_per_day: int


class DayUsage(BaseModel):
    day: date
    question: int = 0
    search: int = 0
    upload: int = 0


class UsageOut(BaseModel):
    documents: int
    storage_bytes: int
    today: DayUsage
    daily: list[DayUsage]
    limits: Limits


@router.get("", response_model=UsageOut)
async def get_usage(
    access: ViewerAccess,
    session: SessionDep,
    settings: SettingsDep,
    days: Annotated[int, Query(ge=1, le=90)] = 14,
):
    """Stored documents, requests per day (UTC, oldest first) and the limits in force."""
    last = quota.today()
    first = last - timedelta(days=days - 1)
    daily = {first + timedelta(days=i): {} for i in range(days)}
    rows = await session.execute(
        select(UsageCounter.day, UsageCounter.kind, UsageCounter.count).where(
            UsageCounter.workspace_id == access.workspace.id, UsageCounter.day >= first
        )
    )
    for day, kind, count in rows.all():
        if day in daily and kind in quota.KINDS:
            daily[day][kind] = count
    series = [DayUsage(day=day, **counts) for day, counts in daily.items()]
    documents, size = await quota.stored(session, access.workspace.id)
    return UsageOut(
        documents=documents,
        storage_bytes=size,
        today=series[-1],
        daily=series,
        limits=Limits(
            rate_per_minute=settings.rate_limit_per_minute,
            documents=settings.quota_documents,
            storage_mb=settings.quota_storage_mb,
            questions_per_day=settings.quota_questions_per_day,
        ),
    )
