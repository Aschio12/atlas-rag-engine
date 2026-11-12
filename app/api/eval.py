"""Evaluation: golden sets, runs and the feedback loop (Phase 6.1, 6.4, 6.9).

    /eval/sets                      golden sets: questions with known answers, per workspace
    /eval/sets/{id}/import|export   JSONL in and out (the same format the CLI reads)
    /eval/feedback                  your thumbs-down answers, waiting to become tests
    /eval/sets/{id}/promote         turn one into a golden question
    /eval/runs                      start an evaluation of the workspace's collections; follow it;
                                    read its report; compare two

Readers can see sets and runs; members can change sets and start runs. Feedback is private to the
person who gave it: you can only list and promote answers from your own conversations.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import MemberAccess, ViewerAccess
from app.core.deps import SessionDep
from app.core.errors import BadRequest, Conflict, NotFound
from app.db.models import (
    Collection,
    Conversation,
    EvalRun,
    EvalStatus,
    GoldenItem,
    GoldenSet,
    Message,
    MessageRole,
)
from app.eval import compare as compare_mod
from app.eval import golden, service
from app.eval.config import EvalConfig
from app.eval.golden import EvalItem
from app.eval.report import HEADLINE
from app.retrieve.options import RerankOptions, RetrievalOptions

router = APIRouter(prefix="/workspaces/{workspace_id}/eval", tags=["evaluation"])
Name = Annotated[str, Field(min_length=1, max_length=120)]


# ---- golden sets ----------------------------------------------------------------------------


class SetCreate(BaseModel):
    name: Name
    description: str = Field("", max_length=2000)
    jsonl: str | None = Field(
        None, max_length=2_000_000, description="Questions to start with, one JSON object per line"
    )


class SetUpdate(BaseModel):
    name: Name | None = None
    description: str | None = Field(None, max_length=2000)


class SetBrief(BaseModel):
    id: uuid.UUID
    name: str
    description: str
    questions: int
    answerable: int
    unreviewed: int
    created_at: datetime
    updated_at: datetime


class ItemOut(BaseModel):
    id: str = Field(description="The question's id inside the set")
    question: str
    evidence: list[dict[str, str]]
    answerable: bool
    reference: str
    tag: str
    source: str
    reviewed: bool
    smoke: bool
    message_id: uuid.UUID | None


class SetOut(SetBrief):
    items: list[ItemOut]


class ItemIn(BaseModel):
    id: str
    question: str
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    answerable: bool = True
    reference: str = ""
    tag: str = ""
    source: str = "hand"
    reviewed: bool = True
    smoke: bool = False

    def parse(self) -> EvalItem:
        try:
            return golden.parse_item(self.model_dump())
        except ValueError as exc:
            raise BadRequest(str(exc)) from None


class ItemPatch(BaseModel):
    question: str | None = None
    evidence: list[dict[str, Any]] | None = None
    answerable: bool | None = None
    reference: str | None = None
    tag: str | None = None
    reviewed: bool | None = None
    smoke: bool | None = None


class Import(BaseModel):
    jsonl: str = Field(max_length=2_000_000)
    replace: bool = Field(False, description="Clear the set first instead of adding to it")


async def _set(session: AsyncSession, workspace_id: uuid.UUID, set_id: uuid.UUID) -> GoldenSet:
    row = (
        await session.execute(
            select(GoldenSet).where(GoldenSet.id == set_id, GoldenSet.workspace_id == workspace_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFound("Golden set not found")
    return row


def _item_out(row: GoldenItem) -> ItemOut:
    return ItemOut(
        id=row.ref, question=row.question, evidence=row.evidence, answerable=row.answerable,
        reference=row.reference, tag=row.tag, source=row.source, reviewed=row.reviewed,
        smoke=row.smoke, message_id=row.message_id,
    )  # fmt: skip


async def _counts(
    session: AsyncSession, set_ids: list[uuid.UUID]
) -> dict[uuid.UUID, tuple[int, int, int]]:
    rows = await session.execute(
        select(
            GoldenItem.set_id,
            func.count(),
            func.sum(case((GoldenItem.answerable, 1), else_=0)),
            func.sum(case((GoldenItem.reviewed, 0), else_=1)),
        )
        .where(GoldenItem.set_id.in_(set_ids))
        .group_by(GoldenItem.set_id)
    )
    return {sid: (int(n), int(a or 0), int(u or 0)) for sid, n, a, u in rows}


def _brief(row: GoldenSet, counts: dict[uuid.UUID, tuple[int, int, int]]) -> SetBrief:
    n, a, u = counts.get(row.id, (0, 0, 0))
    return SetBrief(
        id=row.id, name=row.name, description=row.description, questions=n, answerable=a,
        unreviewed=u, created_at=row.created_at, updated_at=row.updated_at,
    )  # fmt: skip


@router.get("/sets", response_model=list[SetBrief])
async def list_sets(access: ViewerAccess, session: SessionDep):
    rows = list(
        (
            await session.execute(
                select(GoldenSet)
                .where(GoldenSet.workspace_id == access.workspace.id)
                .order_by(GoldenSet.name)
            )
        ).scalars()
    )
    counts = await _counts(session, [r.id for r in rows])
    return [_brief(r, counts) for r in rows]


@router.post("/sets", status_code=201, response_model=SetBrief)
async def create_set(body: SetCreate, access: MemberAccess, session: SessionDep):
    items: list[EvalItem] = []
    if body.jsonl:
        try:
            items = golden.parse_lines(body.jsonl)
        except ValueError as exc:
            raise BadRequest(str(exc)) from None
    row = GoldenSet(
        id=uuid.uuid4(), workspace_id=access.workspace.id, name=body.name.strip(),
        description=body.description, created_at=service._now(), updated_at=service._now(),
    )  # fmt: skip
    session.add(row)
    try:
        await session.flush()
    except IntegrityError:
        await session.rollback()
        raise Conflict(f"A golden set named {body.name!r} already exists") from None
    if items:
        await service.add_items(session, row, items)
    await session.commit()
    return _brief(row, await _counts(session, [row.id]))


@router.get("/sets/{set_id}", response_model=SetOut)
async def get_set(set_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    row = await _set(session, access.workspace.id, set_id)
    items = (
        await session.execute(
            select(GoldenItem).where(GoldenItem.set_id == row.id).order_by(GoldenItem.ref)
        )
    ).scalars()
    return SetOut(
        **_brief(row, await _counts(session, [row.id])).model_dump(),
        items=[_item_out(i) for i in items],
    )


@router.patch("/sets/{set_id}", response_model=SetBrief)
async def update_set(set_id: uuid.UUID, body: SetUpdate, access: MemberAccess, session: SessionDep):
    row = await _set(session, access.workspace.id, set_id)
    if body.name is not None:
        row.name = body.name.strip()
    if body.description is not None:
        row.description = body.description
    row.updated_at = service._now()
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise Conflict(f"A golden set named {body.name!r} already exists") from None
    return _brief(row, await _counts(session, [row.id]))


@router.delete("/sets/{set_id}", status_code=204)
async def delete_set(set_id: uuid.UUID, access: MemberAccess, session: SessionDep):
    await session.delete(await _set(session, access.workspace.id, set_id))
    await session.commit()
    return Response(status_code=204)


@router.post("/sets/{set_id}/items", status_code=201, response_model=ItemOut)
async def add_item(set_id: uuid.UUID, body: ItemIn, access: MemberAccess, session: SessionDep):
    row = await _set(session, access.workspace.id, set_id)
    item = body.parse()
    try:
        await service.add_items(session, row, [item])
    except ValueError as exc:
        raise Conflict(str(exc)) from None
    await session.commit()
    created = (
        await session.execute(
            select(GoldenItem).where(GoldenItem.set_id == row.id, GoldenItem.ref == item.id)
        )
    ).scalar_one()
    return _item_out(created)


@router.post("/sets/{set_id}/import", response_model=SetBrief)
async def import_items(set_id: uuid.UUID, body: Import, access: MemberAccess, session: SessionDep):
    row = await _set(session, access.workspace.id, set_id)
    try:
        items = golden.parse_lines(body.jsonl)
        await service.add_items(session, row, items, replace=body.replace)
    except ValueError as exc:
        await session.rollback()
        raise BadRequest(str(exc)) from None
    await session.commit()
    return _brief(row, await _counts(session, [row.id]))


@router.get("/sets/{set_id}/export")
async def export_set(set_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    """The set as JSONL, the format `atlas eval` reads."""
    row = await _set(session, access.workspace.id, set_id)
    items = await service.load_items(session, row.id)
    return Response(
        golden.dump_lines(items),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{row.name}.jsonl"'},
    )


async def _item(session: AsyncSession, row: GoldenSet, ref: str) -> GoldenItem:
    item = (
        await session.execute(
            select(GoldenItem).where(GoldenItem.set_id == row.id, GoldenItem.ref == ref)
        )
    ).scalar_one_or_none()
    if item is None:
        raise NotFound("Question not found")
    return item


@router.patch("/sets/{set_id}/items/{ref}", response_model=ItemOut)
async def update_item(
    set_id: uuid.UUID, ref: str, body: ItemPatch, access: MemberAccess, session: SessionDep
):
    """Edit a question. Setting `reviewed` is how a person signs off a drafted or promoted one."""
    row = await _set(session, access.workspace.id, set_id)
    item = await _item(session, row, ref)
    merged = {**to_dict(item), **body.model_dump(exclude_none=True)}
    try:
        checked = golden.parse_item(merged)
    except ValueError as exc:
        raise BadRequest(str(exc)) from None
    item.question, item.reference, item.tag = checked.question, checked.reference, checked.tag
    item.evidence = [{"document": e.document, "contains": e.contains} for e in checked.evidence]
    item.answerable, item.reviewed, item.smoke = checked.answerable, checked.reviewed, checked.smoke
    item.updated_at = service._now()
    await session.commit()
    return _item_out(item)


def to_dict(item: GoldenItem) -> dict[str, Any]:
    return service.to_item(item).to_dict() | {"answerable": item.answerable}


@router.delete("/sets/{set_id}/items/{ref}", status_code=204)
async def delete_item(set_id: uuid.UUID, ref: str, access: MemberAccess, session: SessionDep):
    row = await _set(session, access.workspace.id, set_id)
    await session.delete(await _item(session, row, ref))
    await session.commit()
    return Response(status_code=204)


# ---- feedback becomes tests (6.9) -----------------------------------------------------------


class FeedbackOut(BaseModel):
    message_id: uuid.UUID
    conversation_id: uuid.UUID
    question: str
    answer: str
    cited_documents: list[str]
    abstained: bool
    created_at: datetime
    promoted_to: list[str] = Field(description="Golden sets that already hold it")


class Promote(BaseModel):
    message_id: uuid.UUID
    id: str | None = Field(None, description="The question's id; default fb-<start of message id>")
    evidence: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Where the right answer is: [{document, contains}]. Needed unless the "
        "question is unanswerable",
    )
    answerable: bool = True
    reference: str = Field("", max_length=2000, description="What the answer should have said")
    tag: str = "feedback"


async def _own_thumbs_down(
    session: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID
) -> list[tuple[Message, Message | None]]:
    """(answer, the question before it) for every thumbs-down answer of the user's own."""
    answers = list(
        (
            await session.execute(
                select(Message)
                .join(Conversation, Conversation.id == Message.conversation_id)
                .where(
                    Conversation.workspace_id == workspace_id,
                    Conversation.user_id == user_id,
                    Message.role == MessageRole.ASSISTANT,
                    Message.feedback == -1,
                )
                .order_by(Message.created_at.desc())
                .limit(200)
            )
        ).scalars()
    )
    pairs = []
    for answer in answers:
        question = (
            await session.execute(
                select(Message)
                .where(
                    Message.conversation_id == answer.conversation_id,
                    Message.role == MessageRole.USER,
                    Message.created_at <= answer.created_at,
                )
                .order_by(Message.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        pairs.append((answer, question))
    return pairs


@router.get("/feedback", response_model=list[FeedbackOut])
async def list_feedback(access: ViewerAccess, session: SessionDep):
    """Your answers marked thumbs-down, with the question each answered. Private to you."""
    pairs = await _own_thumbs_down(session, access.workspace.id, access.user.id)
    promoted: dict[uuid.UUID, list[str]] = {}
    if pairs:
        rows = await session.execute(
            select(GoldenItem.message_id, GoldenSet.name)
            .join(GoldenSet, GoldenSet.id == GoldenItem.set_id)
            .where(GoldenItem.message_id.in_([a.id for a, _ in pairs]))
        )
        for message_id, name in rows:
            promoted.setdefault(message_id, []).append(name)
    out = []
    for answer, question in pairs:
        meta = answer.meta or {}
        titles = list(
            dict.fromkeys(s.get("title", "") for s in meta.get("sources", []) if s.get("title"))
        )
        out.append(
            FeedbackOut(
                message_id=answer.id, conversation_id=answer.conversation_id,
                question=question.content if question else "", answer=answer.content,
                cited_documents=titles, abstained=bool(meta.get("abstained")),
                created_at=answer.created_at, promoted_to=promoted.get(answer.id, []),
            )
        )  # fmt: skip
    return out


@router.post("/sets/{set_id}/promote", status_code=201, response_model=ItemOut)
async def promote(set_id: uuid.UUID, body: Promote, access: MemberAccess, session: SessionDep):
    """Make a thumbs-down answer a test. The question is the one that was asked; you say where the
    right answer is (or that the documents cannot answer it). It starts unreviewed."""
    row = await _set(session, access.workspace.id, set_id)
    pairs = await _own_thumbs_down(session, access.workspace.id, access.user.id)
    found = next(((a, q) for a, q in pairs if a.id == body.message_id), None)
    if found is None or found[1] is None:
        raise NotFound("No thumbs-down answer of yours with that id")
    _, question = found
    item = ItemIn(
        id=body.id or f"fb-{str(body.message_id)[:8]}",
        question=question.content[: golden.MAX_QUESTION],
        evidence=[] if not body.answerable else body.evidence,
        answerable=body.answerable,
        reference=body.reference,
        tag=body.tag,
        source="feedback",
        reviewed=False,
    ).parse()
    already = (
        await session.execute(
            select(GoldenItem.id).where(
                GoldenItem.set_id == row.id, GoldenItem.message_id == body.message_id
            )
        )
    ).first()
    if already:
        raise Conflict("That answer is already in this set")
    try:
        await service.add_items(session, row, [item])
    except ValueError as exc:
        raise Conflict(str(exc)) from None
    created = (
        await session.execute(
            select(GoldenItem).where(GoldenItem.set_id == row.id, GoldenItem.ref == item.id)
        )
    ).scalar_one()
    created.message_id = body.message_id
    await session.commit()
    return _item_out(created)


# ---- runs -----------------------------------------------------------------------------------


class RunStart(BaseModel):
    set_id: uuid.UUID
    config: EvalConfig | None = Field(
        None, description="What to evaluate; default: hybrid search, reranked if available"
    )
    collection_ids: list[uuid.UUID] | None = Field(None, max_length=50)
    smoke: bool = Field(False, description="Only the questions marked smoke")
    reviewed_only: bool = Field(False, description="Skip questions nobody has reviewed")


class RunBrief(BaseModel):
    id: uuid.UUID
    suite: str
    config_name: str
    status: str
    progress: int
    metrics: dict[str, float]
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class RunOut(RunBrief):
    config: dict[str, Any]
    report: dict[str, Any] | None


def _run_brief(r: EvalRun) -> RunBrief:
    config = (r.config or {}).get("config", {})
    return RunBrief(
        id=r.id, suite=r.suite, config_name=config.get("name", ""), status=r.status.value,
        progress=r.progress, metrics={k: v for k, v in (r.metrics or {}).items() if k in HEADLINE},
        error=r.error, created_at=r.created_at, finished_at=r.finished_at,
    )  # fmt: skip


async def _run(session: AsyncSession, workspace_id: uuid.UUID, run_id: uuid.UUID) -> EvalRun:
    row = (
        await session.execute(
            select(EvalRun).where(EvalRun.id == run_id, EvalRun.workspace_id == workspace_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFound("Evaluation run not found")
    return row


@router.post("/runs", status_code=202, response_model=RunBrief)
async def start_run(body: RunStart, access: MemberAccess, request: Request, session: SessionDep):
    """Evaluate the workspace's collections on a golden set. Returns at once; poll the run."""
    golden_set = await _set(session, access.workspace.id, body.set_id)
    providers = request.app.state.providers
    config = body.config or EvalConfig(
        name="default",
        retrieval=RetrievalOptions(
            top_k=8, rerank=RerankOptions(enabled=providers.reranker is not None)
        ),
    )
    if config.chunking is not None or config.chunking_strategy is not None:
        raise BadRequest(
            "Chunking is fixed when a collection is created; to compare chunkers use "
            "`atlas eval ablate`, which builds its own collections"
        )
    if config.retrieval.rerank.enabled and providers.reranker is None:
        raise BadRequest("Reranking was requested but none is configured")
    available = {
        c.id
        for c in (
            await session.execute(
                select(Collection).where(Collection.workspace_id == access.workspace.id)
            )
        ).scalars()
    }
    if not available:
        raise BadRequest("The workspace has no collections to evaluate")
    if body.collection_ids and not set(body.collection_ids) <= available:
        raise NotFound("One of the collections was not found")
    try:  # the questions must be selectable before a run is recorded
        golden.select(
            await service.load_items(session, golden_set.id),
            smoke=body.smoke,
            reviewed_only=body.reviewed_only,
        )
    except ValueError as exc:
        raise BadRequest(str(exc)) from None
    sessionmaker = request.app.state.sessionmaker
    run_id = await service.start_run(
        sessionmaker, workspace_id=access.workspace.id, golden_set=golden_set, config=config,
        created_by=access.user.id,
        options={
            "smoke": body.smoke, "reviewed_only": body.reviewed_only,
            "collection_ids": [str(c) for c in body.collection_ids or []],
        },
    )  # fmt: skip

    async def job() -> None:
        await service.execute_run(
            sessionmaker, providers, request.app.state.blobs, request.app.state.settings, run_id
        )

    request.app.state.eval_manager.start(run_id, job)
    run = await _run(session, access.workspace.id, run_id)
    return _run_brief(run)


@router.get("/runs", response_model=list[RunBrief])
async def list_runs(
    access: ViewerAccess,
    session: SessionDep,
    set_id: uuid.UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
):
    where = [EvalRun.workspace_id == access.workspace.id]
    if set_id:
        where.append(EvalRun.golden_set_id == set_id)
    rows = (
        await session.execute(
            select(EvalRun)
            .where(*where)
            .order_by(EvalRun.created_at.desc(), EvalRun.id)
            .limit(limit)
        )
    ).scalars()
    return [_run_brief(r) for r in rows]


@router.get("/compare")
async def compare_runs(base: uuid.UUID, head: uuid.UUID, access: ViewerAccess, session: SessionDep):
    """How two completed runs differ, metric by metric."""
    runs = []
    for run_id in (base, head):
        run = await _run(session, access.workspace.id, run_id)
        if run.status != EvalStatus.COMPLETED or not run.report:
            raise BadRequest("Both runs must be completed")
        runs.append(run)
    deltas = compare_mod.compare(runs[0].report, runs[1].report)
    return {
        "base": _run_brief(runs[0]),
        "head": _run_brief(runs[1]),
        "deltas": [
            {
                "metric": d.metric,
                "base": d.base,
                "head": d.head,
                "change": d.change,
                "verdict": d.verdict,
            }
            for d in deltas
        ],
    }


@router.get("/runs/{run_id}", response_model=RunOut)
async def get_run(run_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    run = await _run(session, access.workspace.id, run_id)
    return RunOut(**_run_brief(run).model_dump(), config=run.config, report=run.report)


@router.get("/runs/{run_id}/report.md")
async def run_report(run_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    """The report as Markdown, ready to paste into a README or a pull request."""
    from app.eval.report import EvalReport, ItemResult

    run = await _run(session, access.workspace.id, run_id)
    if run.status != EvalStatus.COMPLETED or not run.report:
        raise BadRequest("The run has no report yet")
    data = run.report
    results = [
        ItemResult(
            id=i["id"], tag=i["tag"], question=i["question"], answerable=i["answerable"],
            reviewed=i.get("reviewed", True), retrieval=i["retrieval"],
            first_relevant_rank=i["first_relevant_rank"], answered=i["answered"],
            abstained=i["abstained"], refused=i["refused"], error=i["error"],
            generation=i["generation"], unsupported_claims=i["unsupported_claims"],
            latency_ms=i["latency_ms"], tokens=i["tokens"], cost_usd=i["cost_usd"],
        )
        for i in data.get("items", [])
    ]  # fmt: skip
    report = EvalReport(
        data["meta"],
        data["config"],
        results,
        tuple(data["config"].get("ks", golden_ks(data))),
        data.get("judge_fallbacks", 0),
    )
    return Response(report.to_markdown(), media_type="text/markdown")


def golden_ks(data: dict[str, Any]) -> tuple[int, ...]:
    found = sorted({int(k.split("@")[1]) for k in data["metrics"] if k.startswith("recall@")})
    return tuple(found) or (5,)


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(
    run_id: uuid.UUID, access: MemberAccess, request: Request, session: SessionDep
):
    run = await _run(session, access.workspace.id, run_id)
    await request.app.state.eval_manager.cancel(run.id)
    await session.delete(run)
    await session.commit()
    return Response(status_code=204)
