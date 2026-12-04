"""Workspace API keys, for programs such as MCP clients (Phase 10.7). Admins only; a key is
shown once and only its hash is stored."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AdminAccess
from app.core.deps import SessionDep
from app.core.errors import Conflict, NotFound, Unauthorized
from app.db.models import ApiKey

router = APIRouter(prefix="/workspaces/{workspace_id}/api-keys", tags=["api keys"])

PREFIX = "atlas_sk_"
MAX_KEYS = 20


class KeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class KeyOut(BaseModel):
    id: uuid.UUID
    name: str
    prefix: str
    last_used_at: datetime | None
    created_at: datetime


class KeyCreated(KeyOut):
    key: str = Field(description="Shown only now")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def authenticate(request: Request, session: AsyncSession) -> ApiKey:
    """The key in `Authorization: Bearer atlas_sk_...`, or 401."""
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not value.startswith(PREFIX) or len(value) > 200:
        raise Unauthorized("An Atlas API key is required")
    row = (
        await session.execute(select(ApiKey).where(ApiKey.key_hash == hash_key(value)))
    ).scalar_one_or_none()
    if row is None:
        raise Unauthorized("Unknown or revoked API key")
    row.last_used_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(row)
    return row


@router.get("", response_model=list[KeyOut])
async def list_keys(access: AdminAccess, session: SessionDep):
    rows = await session.execute(
        select(ApiKey)
        .where(ApiKey.workspace_id == access.workspace.id)
        .order_by(ApiKey.created_at, ApiKey.id)
    )
    return [KeyOut.model_validate(k, from_attributes=True) for k in rows.scalars()]


@router.post("", status_code=201, response_model=KeyCreated)
async def create_key(body: KeyCreate, access: AdminAccess, session: SessionDep):
    total = (
        await session.execute(
            select(func.count())
            .select_from(ApiKey)
            .where(ApiKey.workspace_id == access.workspace.id)
        )
    ).scalar_one()
    if total >= MAX_KEYS:
        raise Conflict(f"A workspace can hold at most {MAX_KEYS} API keys")
    key = PREFIX + secrets.token_urlsafe(32)
    row = ApiKey(
        id=uuid.uuid4(),
        workspace_id=access.workspace.id,
        name=body.name.strip() or "key",
        prefix=key[:14],
        key_hash=hash_key(key),
        created_by=access.user.id,
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return KeyCreated(**KeyOut.model_validate(row, from_attributes=True).model_dump(), key=key)


@router.delete("/{key_id}", status_code=204)
async def revoke_key(key_id: uuid.UUID, access: AdminAccess, session: SessionDep):
    row = (
        await session.execute(
            select(ApiKey).where(ApiKey.id == key_id, ApiKey.workspace_id == access.workspace.id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFound("API key not found")
    await session.delete(row)
    await session.commit()
    return Response(status_code=204)
