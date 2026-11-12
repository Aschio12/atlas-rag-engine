"""The graph ingestion stage (Phase 5.6): after a document is searchable, extract its entities and
relations. It runs last, so a graph problem can never make a document unsearchable, and it does
nothing for collections that did not ask for a graph."""

from __future__ import annotations

import asyncio
import logging
import uuid

from sqlalchemy import select

from app.db.models import Chunk, KgEntity, KgRelation
from app.graph import vectors
from app.graph.config import GraphConfig
from app.graph.extract import Extraction, extract_heuristic, extract_llm
from app.graph.store import Applied, apply_extractions
from app.ingest.pipeline import StageContext
from app.providers.registry import Providers

log = logging.getLogger("atlas.graph")


def uses_llm(cfg: GraphConfig, providers: Providers) -> bool:
    if cfg.extractor == "llm":
        return True
    return cfg.extractor == "auto" and providers.llm.name != "fake"


async def sync_vectors(providers: Providers, session, collection, applied: Applied) -> None:
    """Bring the graph's vector points in line with what was just written."""
    await vectors.remove(
        providers, collection.id, [*applied.removed_entities, *applied.removed_relations]
    )
    items = []
    if applied.touched_entities:
        rows = await session.execute(
            select(KgEntity).where(KgEntity.id.in_(applied.touched_entities))
        )
        for e in rows.scalars():
            items.append(
                (
                    e.id,
                    "entity",
                    vectors.entity_text(e.name, e.type, e.description),
                    {"entity_id": str(e.id), "name": e.name},
                )
            )
    if applied.touched_relations:
        rows = await session.execute(
            select(KgRelation).where(KgRelation.id.in_(applied.touched_relations))
        )
        relations = list(rows.scalars())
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
        for r in relations:
            text = vectors.relation_text(
                names.get(r.source_id, "?"), r.predicate, names.get(r.target_id, "?"), r.description
            )
            items.append((r.id, "relation", text, {"relation_id": str(r.id)}))
    await vectors.upsert(
        providers, collection.id, collection.embed_model, collection.workspace_id, items
    )


async def graph_stage(ctx: StageContext) -> None:
    doc, col = ctx.document, ctx.collection
    cfg = GraphConfig.model_validate(col.graph_config or {})
    if not cfg.enabled:
        return
    rows = (
        (
            await ctx.session.execute(
                select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.ordinal)
            )
        )
        .scalars()
        .all()
    )
    chunks = [c for c in rows if (c.meta or {}).get("kind", "chunk") != "parent"]
    truncated = len(chunks) > cfg.max_chunks
    chunks = chunks[: cfg.max_chunks]
    use_llm = uses_llm(cfg, ctx.providers)
    gate = asyncio.Semaphore(cfg.concurrency)
    done = 0

    async def one(chunk: Chunk) -> tuple[uuid.UUID, Extraction]:
        nonlocal done
        async with gate:
            if use_llm:
                extraction = await extract_llm(
                    ctx.providers.llm, chunk.text, doc.title, cfg.max_entities_per_chunk
                )
            else:
                extraction = extract_heuristic(chunk.text, cfg.max_entities_per_chunk)
        done += 1
        await ctx.progress(done / max(len(chunks), 1))
        return chunk.id, extraction

    items = await asyncio.gather(*(one(c) for c in chunks))
    applied = await apply_extractions(ctx.session, col.id, doc, list(items))
    await sync_vectors(ctx.providers, ctx.session, col, applied)
    doc.meta = {
        **(doc.meta or {}),
        "graph": {
            "extractor": "llm" if use_llm else "heuristic",
            "chunks": len(chunks),
            "truncated": truncated,
            "entities": len({i for i in applied.touched_entities}),
            "relations": len(applied.touched_relations),
            "mentions": applied.mentions,
        },
    }
    col.graph_state = {**(col.graph_state or {}), "stale": True}
    runner = getattr(ctx, "graph_runner", None)
    if runner is not None:
        runner.schedule(col.id)
    log.info(
        "document graphed", extra={"document_id": str(doc.id), "entities": applied.created_entities}
    )
