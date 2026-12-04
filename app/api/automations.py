"""Automations (Phase 9.4): a trigger (schedule, new document, webhook) and an action (run an
agent, post its answer to Slack, a webhook or email, refresh a connector).

Reading is open to the workspace; creating and changing them needs the admin role, because they
spend model calls on their own and can send answers outside the workspace. A webhook address is
write-only: it is never returned, only the host it points to.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from datetime import datetime, timedelta
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Header, Query, Request, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.profiles import get_agent
from app.automations import outbound
from app.automations.actions import member_email
from app.automations.runner import next_run, now
from app.automations.schedule import parse_cron, shortest_gap_s
from app.automations.specs import (
    Action,
    PostSummaryAction,
    RefreshSourceAction,
    ScheduleTrigger,
    Trigger,
    WebhookTrigger,
)
from app.core import secrets_box
from app.core.auth import AdminAccess, ViewerAccess
from app.core.deps import SessionDep, SettingsDep
from app.core.errors import BadRequest, Conflict, NotFound, TooManyRequests
from app.db.models import Automation, AutomationRun, Collection, Source

router = APIRouter(prefix="/workspaces/{workspace_id}/automations", tags=["automations"])
hooks = APIRouter(tags=["automations"])

MAX_AUTOMATIONS = 50
MAX_PENDING = 5


class AutomationBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    enabled: bool = True
    trigger: Trigger
    action: Action

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class EnabledUpdate(BaseModel):
    enabled: bool


class AutomationOut(BaseModel):
    id: uuid.UUID
    name: str
    enabled: bool
    trigger: dict[str, Any]
    action: dict[str, Any] = Field(
        description="A webhook address is replaced by `url_hint`, its host"
    )
    next_run_at: datetime | None
    last_run_at: datetime | None
    last_status: str | None
    created_at: datetime


class AutomationSaved(AutomationOut):
    token: str | None = Field(
        None, description="The webhook secret, shown only when it is created or replaced"
    )


class AutomationOptions(BaseModel):
    email_enabled: bool
    min_interval_s: int


class AutomationQueued(BaseModel):
    run_id: uuid.UUID


class AutomationRunOut(BaseModel):
    id: uuid.UUID
    trigger: str
    status: str
    detail: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class WebhookToken(BaseModel):
    token: str


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hint(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname}/…"


def redacted(action: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in action.items() if k != "url"}
    url = action.get("url")
    if url and "url_hint" not in out and url.startswith("http"):  # saved before encryption
        out["url_hint"] = hint(url)
    return out


def _out(a: Automation, token: str | None = None) -> AutomationSaved:
    return AutomationSaved(
        id=a.id,
        name=a.name,
        enabled=a.enabled,
        trigger=a.trigger,
        action=redacted(a.action),
        next_run_at=a.next_run_at,
        last_run_at=a.last_run_at,
        last_status=a.last_status,
        created_at=a.created_at,
        token=token,
    )


async def _get(session: AsyncSession, workspace_id: uuid.UUID, automation_id: uuid.UUID):
    row = (
        await session.execute(
            select(Automation).where(
                Automation.id == automation_id, Automation.workspace_id == workspace_id
            )
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFound("Automation not found")
    return row


async def _validated(
    request: Request,
    session: AsyncSession,
    settings,
    workspace_id: uuid.UUID,
    body: AutomationBody,
    previous: Automation | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The trigger and action to store, after checking that everything they name exists here."""
    trigger, action = body.trigger, body.action
    if isinstance(trigger, ScheduleTrigger):
        try:
            cron = parse_cron(trigger.cron)
            gap = shortest_gap_s(cron, now(), trigger.timezone)
        except ValueError as exc:
            raise BadRequest(f"Invalid schedule: {exc}") from None
        if gap < settings.automation_min_interval_s:
            minutes = settings.automation_min_interval_s // 60
            raise BadRequest(f"A schedule may not run more often than every {minutes} minutes")
    elif getattr(trigger, "collection_id", None) is not None:
        found = await session.execute(
            select(Collection.id).where(
                Collection.id == trigger.collection_id, Collection.workspace_id == workspace_id
            )
        )
        if found.first() is None:
            raise NotFound("Collection not found")

    stored = action.model_dump(mode="json")
    if isinstance(action, RefreshSourceAction):
        found = await session.execute(
            select(Source.id)
            .join(Collection, Collection.id == Source.collection_id)
            .where(Source.id == action.source_id, Collection.workspace_id == workspace_id)
        )
        if found.first() is None:
            raise NotFound("Source not found")
    else:
        await get_agent(session, workspace_id, action.agent_id)

    if isinstance(action, PostSummaryAction):
        if action.channel == "email":
            if not settings.email_enabled:
                raise BadRequest("Email is not set up on this server")
            to = await member_email(request.app, workspace_id, action.to or "")
            if to is None:
                raise BadRequest("Email can only be sent to a member of this workspace")
            stored["to"], stored["url"] = to, None
        else:
            url = (action.url or "").strip()
            if not url and previous and previous.action.get("channel") == action.channel:
                try:  # unchanged: it is never sent back
                    url = secrets_box.unseal(previous.action.get("url") or "", settings)
                except secrets_box.SecretUnreadable:
                    url = ""
            if not url:
                raise BadRequest("An address to post to is required")
            try:
                await outbound.check_webhook_url(url, settings, request.app.state.url_resolver)
            except outbound.DeliveryError as exc:
                raise BadRequest(str(exc)) from None
            stored["url"], stored["url_hint"] = secrets_box.seal(url, settings), hint(url)
            stored["to"] = None
    return trigger.model_dump(mode="json"), stored


def _schedule(automation: Automation) -> None:
    automation.next_run_at = (
        next_run(automation.trigger, now())
        if automation.enabled and automation.trigger_type == "schedule"
        else None
    )


async def _save(session: AsyncSession, automation: Automation, token: str | None = None):
    name = automation.name
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise Conflict(f"An automation named {name!r} already exists") from None
    await session.refresh(automation)
    return _out(automation, token)


@router.get("", response_model=list[AutomationOut])
async def list_automations(access: ViewerAccess, session: SessionDep):
    rows = await session.execute(
        select(Automation)
        .where(Automation.workspace_id == access.workspace.id)
        .order_by(Automation.name)
    )
    return [_out(a) for a in rows.scalars()]


@router.get("/options", response_model=AutomationOptions)
async def automation_options(access: ViewerAccess, settings: SettingsDep):
    return AutomationOptions(
        email_enabled=settings.email_enabled,
        min_interval_s=settings.automation_min_interval_s,
    )


@router.post("", status_code=201, response_model=AutomationSaved)
async def create_automation(
    body: AutomationBody,
    access: AdminAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    total = (
        await session.execute(
            select(func.count())
            .select_from(Automation)
            .where(Automation.workspace_id == access.workspace.id)
        )
    ).scalar_one()
    if total >= MAX_AUTOMATIONS:
        raise Conflict(f"A workspace can hold at most {MAX_AUTOMATIONS} automations")
    trigger, action = await _validated(request, session, settings, access.workspace.id, body)
    token = new_token() if isinstance(body.trigger, WebhookTrigger) else None
    automation = Automation(
        id=uuid.uuid4(),
        workspace_id=access.workspace.id,
        name=body.name,
        enabled=body.enabled,
        trigger_type=body.trigger.type,
        trigger=trigger,
        action_type=body.action.type,
        action=action,
        token_hash=hash_token(token) if token else None,
        created_by=access.user.id,
    )
    _schedule(automation)
    session.add(automation)
    return await _save(session, automation, token)


@router.put("/{automation_id}", response_model=AutomationSaved)
async def update_automation(
    automation_id: uuid.UUID,
    body: AutomationBody,
    access: AdminAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    automation = await _get(session, access.workspace.id, automation_id)
    trigger, action = await _validated(
        request, session, settings, access.workspace.id, body, automation
    )
    token = None
    if isinstance(body.trigger, WebhookTrigger):
        if automation.token_hash is None:
            token = new_token()
            automation.token_hash = hash_token(token)
    else:
        automation.token_hash = None
    automation.name, automation.enabled = body.name, body.enabled
    automation.trigger_type, automation.trigger = body.trigger.type, trigger
    automation.action_type, automation.action = body.action.type, action
    _schedule(automation)
    return await _save(session, automation, token)


@router.patch("/{automation_id}", response_model=AutomationOut)
async def set_enabled(
    automation_id: uuid.UUID, body: EnabledUpdate, access: AdminAccess, session: SessionDep
):
    automation = await _get(session, access.workspace.id, automation_id)
    automation.enabled = body.enabled
    _schedule(automation)
    return await _save(session, automation)


@router.delete("/{automation_id}", status_code=204)
async def delete_automation(automation_id: uuid.UUID, access: AdminAccess, session: SessionDep):
    await session.delete(await _get(session, access.workspace.id, automation_id))
    await session.commit()
    return Response(status_code=204)


async def _pending(session: AsyncSession, automation_id: uuid.UUID) -> int:
    return (
        await session.execute(
            select(func.count())
            .select_from(AutomationRun)
            .where(
                AutomationRun.automation_id == automation_id,
                AutomationRun.status.in_(("queued", "running")),
            )
        )
    ).scalar_one()


@router.post("/{automation_id}/run", status_code=202, response_model=AutomationQueued)
async def run_now(
    automation_id: uuid.UUID, access: AdminAccess, request: Request, session: SessionDep
):
    automation = await _get(session, access.workspace.id, automation_id)
    if await _pending(session, automation.id) >= MAX_PENDING:
        raise TooManyRequests("Several runs of this automation are already waiting")
    return AutomationQueued(
        run_id=await request.app.state.automations.enqueue(automation.id, "manual")
    )


@router.post("/{automation_id}/rotate-token", response_model=WebhookToken)
async def rotate_token(automation_id: uuid.UUID, access: AdminAccess, session: SessionDep):
    """Replace the webhook secret. The old one stops working at once."""
    automation = await _get(session, access.workspace.id, automation_id)
    if automation.trigger_type != "webhook":
        raise BadRequest("Only a webhook automation has a secret")
    token = new_token()
    automation.token_hash = hash_token(token)
    await session.commit()
    return WebhookToken(token=token)


@router.get("/{automation_id}/runs", response_model=list[AutomationRunOut])
async def list_automation_runs(
    automation_id: uuid.UUID,
    access: ViewerAccess,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
):
    automation = await _get(session, access.workspace.id, automation_id)
    rows = await session.execute(
        select(AutomationRun)
        .where(AutomationRun.automation_id == automation.id)
        .order_by(AutomationRun.created_at.desc(), AutomationRun.id)
        .limit(limit)
    )
    return [AutomationRunOut.model_validate(r, from_attributes=True) for r in rows.scalars()]


@hooks.post("/hooks/{automation_id}", status_code=202, response_model=AutomationQueued)
async def webhook(
    automation_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    x_atlas_token: Annotated[str | None, Header(max_length=200)] = None,
    idempotency_key: Annotated[str | None, Header(max_length=100)] = None,
):
    """Fire a webhook automation. Send its secret in `X-Atlas-Token`; no sign-in is involved.
    The request body is not read: nothing from the caller reaches the model."""
    automation = await session.get(Automation, automation_id)
    expected = automation.token_hash if automation else None
    given = hash_token(x_atlas_token or "")
    # the same answer for "no such automation", "off" and "wrong secret"
    if not (
        hmac.compare_digest(given, expected or "0" * 64)
        and automation is not None
        and automation.enabled
        and automation.trigger_type == "webhook"
    ):
        raise NotFound("Not found")
    if idempotency_key:  # a caller retrying the same delivery gets the run it already made
        earlier = await session.execute(
            select(AutomationRun)
            .where(AutomationRun.automation_id == automation.id, AutomationRun.trigger == "webhook")
            .order_by(AutomationRun.created_at.desc())
            .limit(50)
        )
        for run in earlier.scalars():
            if run.detail.get("idempotency_key") == idempotency_key:
                return AutomationQueued(run_id=run.id)
    cooldown = settings.automation_webhook_cooldown_s
    recent = await session.execute(
        select(AutomationRun.id)
        .where(
            AutomationRun.automation_id == automation.id,
            AutomationRun.trigger == "webhook",
            AutomationRun.created_at > now() - timedelta(seconds=cooldown),
        )
        .limit(1)
    )
    if recent.first() is not None or await _pending(session, automation.id) >= MAX_PENDING:
        raise TooManyRequests("This automation was just triggered; try again shortly")
    return AutomationQueued(
        run_id=await request.app.state.automations.enqueue(
            automation.id,
            "webhook",
            {"idempotency_key": idempotency_key} if idempotency_key else None,
        )
    )
