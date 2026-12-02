"""Exploring and maintaining a collection's knowledge graph (Phases 5.6 and 5.7)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import func, or_, select

from app.api.documents import get_collection
from app.core.auth import AdminAccess, ViewerAccess
from app.core.deps import SessionDep
from app.core.errors import BadRequest, NotFound
from app.core.limits import limited
from app.db.models import (
    KgCommunity,
    KgEntity,
    KgMention,
    KgRelation,
)
from app.graph.config import GraphConfig
from app.graph.search import GraphSearch
from app.graph.store import stats
from app.retrieve.resolve import load_rows

router = APIRouter(
    prefix="/workspaces/{workspace_id}/collections/{collection_id}/graph", tags=["graph"]
)
Query_ = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class EntityOut(BaseModel):
    id: uuid.UUID
    name: str
    type: str
    aliases: list[str]
    description: str
    mention_count: int


class RelationOut(BaseModel):
    id: uuid.UUID
    source: str
    source_id: uuid.UUID
    predicate: str
    target: str
    target_id: uuid.UUID
    description: str
    weight: float


class MentionOut(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    page: int | None
    excerpt: str


class EntityDetail(EntityOut):
    relations: list[RelationOut]
    mentions: list[MentionOut]


class CommunityOut(BaseModel):
    id: uuid.UUID
    level: int
    title: str
    summary: str
    size: int
    entity_ids: list[uuid.UUID]
    built_at: datetime


class GraphSummary(BaseModel):
    config: GraphConfig
    state: dict[str, Any]
    entities: int
    relations: int
    communities: int
    top_entities: list[EntityOut]


class GraphSearchRequest(BaseModel):
    query: Query_
    mode: Literal["local", "global", "dual"] = "dual"
    hops: int = Field(1, ge=1, le=3)
    limit: int = Field(10, ge=1, le=50)


class GraphHitOut(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    page: int | None
    score: float
    reasons: list[str]
    excerpt: str


class GraphSearchOut(BaseModel):
    chunks: list[GraphHitOut]
    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    communities: list[dict[str, Any]]
    notes: list[str]


def _entity(e: KgEntity) -> EntityOut:
    return EntityOut(
        id=e.id,
        name=e.name,
        type=e.type,
        aliases=list(e.aliases or []),
        description=e.description or "",
        mention_count=e.mention_count,
    )


@router.get("", response_model=GraphSummary)
async def graph_summary(collection_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    """The collection's graph settings and state, its size and its best-connected entities."""
    collection = await get_collection(session, access.workspace.id, collection_id)
    counts = await stats(session, collection.id)
    top = (
        await session.execute(
            select(KgEntity)
            .where(KgEntity.collection_id == collection.id)
            .order_by(KgEntity.mention_count.desc(), KgEntity.name)
            .limit(10)
        )
    ).scalars()
    return GraphSummary(
        config=GraphConfig.model_validate(collection.graph_config or {}),
        state=collection.graph_state or {},
        top_entities=[_entity(e) for e in top],
        **counts,
    )


@router.get("/entities", response_model=list[EntityOut])
async def list_entities(
    collection_id: uuid.UUID,
    access: ViewerAccess,
    session: SessionDep,
    q: str | None = None,
    type: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Entities, most mentioned first; `q` matches names and aliases."""
    collection = await get_collection(session, access.workspace.id, collection_id)
    where = [KgEntity.collection_id == collection.id]
    if type:
        where.append(KgEntity.type == type.upper())
    if q:
        needle = f"%{q.strip().casefold()}%"
        where.append(or_(KgEntity.norm.like(needle), func.lower(KgEntity.name).like(needle)))
    rows = (
        await session.execute(
            select(KgEntity)
            .where(*where)
            .order_by(KgEntity.mention_count.desc(), KgEntity.name)
            .limit(limit)
            .offset(offset)
        )
    ).scalars()
    return [_entity(e) for e in rows]


@router.get("/entities/{entity_id}", response_model=EntityDetail)
async def entity_detail(
    collection_id: uuid.UUID, entity_id: uuid.UUID, access: ViewerAccess, session: SessionDep
):
    """An entity with its relations (both directions) and the passages that mention it."""
    collection = await get_collection(session, access.workspace.id, collection_id)
    entity = (
        await session.execute(
            select(KgEntity).where(
                KgEntity.id == entity_id, KgEntity.collection_id == collection.id
            )
        )
    ).scalar_one_or_none()
    if entity is None:
        raise NotFound("Entity not found")
    relations = list(
        (
            await session.execute(
                select(KgRelation)
                .where(or_(KgRelation.source_id == entity.id, KgRelation.target_id == entity.id))
                .order_by(KgRelation.weight.desc())
                .limit(100)
            )
        ).scalars()
    )
    names = {
        e.id: e.name
        for e in (
            await session.execute(
                select(KgEntity).where(
                    KgEntity.id.in_({i for r in relations for i in (r.source_id, r.target_id)})
                )
            )
        ).scalars()
    }
    chunk_ids = list(
        (
            await session.execute(
                select(KgMention.chunk_id).where(KgMention.entity_id == entity.id).limit(20)
            )
        ).scalars()
    )
    rows = await load_rows(session, set(chunk_ids))
    mentions = [
        MentionOut(
            chunk_id=c.id,
            document_id=d.id,
            title=d.title,
            page=c.page,
            excerpt=" ".join(c.text.split())[:240],
        )
        for cid in chunk_ids
        if cid in rows
        for c, d in [rows[cid]]
    ]
    return EntityDetail(
        **_entity(entity).model_dump(),
        relations=[
            RelationOut(
                id=r.id,
                source=names.get(r.source_id, "?"),
                source_id=r.source_id,
                predicate=r.predicate,
                target=names.get(r.target_id, "?"),
                target_id=r.target_id,
                description=r.description or "",
                weight=r.weight,
            )
            for r in relations
        ],
        mentions=mentions,
    )


@router.get("/communities", response_model=list[CommunityOut])
async def list_communities(collection_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    """The clusters of related entities with their summaries, largest first."""
    collection = await get_collection(session, access.workspace.id, collection_id)
    rows = (
        await session.execute(
            select(KgCommunity)
            .where(KgCommunity.collection_id == collection.id)
            .order_by(KgCommunity.level, KgCommunity.size.desc(), KgCommunity.title)
        )
    ).scalars()
    return [
        CommunityOut(
            id=c.id,
            level=c.level,
            title=c.title,
            summary=c.summary,
            size=c.size,
            entity_ids=[uuid.UUID(e) for e in c.entity_ids],
            built_at=c.built_at,
        )
        for c in rows
    ]


@router.post("/rebuild", response_model=GraphSummary)
async def rebuild(
    collection_id: uuid.UUID, access: AdminAccess, request: Request, session: SessionDep
):
    """Recompute the communities now (they are also rebuilt automatically after a quiet moment
    whenever documents change the graph). To re-extract entities from the documents, re-index
    the collection."""
    collection = await get_collection(session, access.workspace.id, collection_id)
    if not GraphConfig.model_validate(collection.graph_config or {}).enabled:
        raise BadRequest("This collection has no knowledge graph; create it with graph.enabled")
    await request.app.state.graph_runner.rebuild(collection.id)
    await session.refresh(collection)
    return await graph_summary(collection_id, access, session)


@router.post("/search", response_model=GraphSearchOut, dependencies=[Depends(limited("search"))])
async def graph_search(
    collection_id: uuid.UUID,
    body: GraphSearchRequest,
    access: ViewerAccess,
    request: Request,
    session: SessionDep,
):
    """Search through the graph alone and show how it got there: the entities, relations and
    communities matched and the passages they point to. (A normal search can include the graph:
    `graph: {"enabled": true}`.)"""
    collection = await get_collection(session, access.workspace.id, collection_id)
    if not GraphConfig.model_validate(collection.graph_config or {}).enabled:
        raise BadRequest("This collection has no knowledge graph")
    providers = request.app.state.providers
    result = await GraphSearch(session, providers).search(
        body.query,
        collection,
        body.mode,
        hops=body.hops,
        limit=body.limit,
        llm=providers.llm if body.mode == "dual" else None,
    )
    rows = await load_rows(session, {h.chunk_id for h in result.chunks})
    chunks = []
    for hit in result.chunks:
        if hit.chunk_id in rows:
            chunk, doc = rows[hit.chunk_id]
            chunks.append(
                GraphHitOut(
                    chunk_id=chunk.id,
                    document_id=doc.id,
                    title=doc.title,
                    page=chunk.page,
                    score=round(hit.score, 4),
                    reasons=hit.reasons,
                    excerpt=" ".join(chunk.text.split())[:300],
                )
            )
    return GraphSearchOut(
        chunks=chunks,
        entities=result.entities,
        relations=result.relations,
        communities=result.communities,
        notes=result.notes,
    )
