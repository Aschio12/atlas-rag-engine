"""Communities (Phase 5.7): clusters of closely connected entities, each with a written summary.

Questions like "what are the main themes in these documents?" or "how is the product line
organised?" have no single passage as an answer; they need an overview of how things group. The
graph is clustered by modularity (the Louvain method from `networkx`, which works level by level, so
a finer and a coarser grouping are both kept) and each cluster gets a title and a summary from the
model, or, with no model, a plain listing of its main entities and relations.

The plan names Leiden clustering. Leiden refines Louvain and needs compiled extensions (igraph and
leidenalg); Louvain optimises the same modularity objective with a pure-Python dependency, which
fits this project's footprint. A Leiden implementation can replace `detect` without touching
anything else: it only has to return groups of entity ids.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Collection, KgCommunity, KgEntity, KgRelation
from app.generate import prompts
from app.graph import vectors
from app.graph.config import GraphConfig
from app.graph.store import prune, refresh_counts
from app.providers.base import LLM, ChatMessage
from app.providers.errors import ProviderError
from app.providers.registry import Providers

MAX_LLM_SUMMARIES = 40  # cost cap: bigger graphs get plain summaries for the smallest groups
SUMMARY_CONCURRENCY = 3
MAX_LISTED = 25


@dataclass
class Group:
    level: int  # 0 = finest
    entity_ids: list[uuid.UUID]


def detect(
    edges: list[tuple[uuid.UUID, uuid.UUID, float]], *, min_size: int = 3, seed: int = 42
) -> list[Group]:
    """Cluster entities that are connected by relations. Returns the finest grouping (level 0) and,
    when clustering found a coarser one, that too (level 1). Groups below `min_size` are dropped."""
    import networkx as nx

    graph = nx.Graph()
    for a, b, weight in edges:
        if a != b:
            previous = graph.get_edge_data(a, b, {"weight": 0.0})["weight"]
            graph.add_edge(a, b, weight=previous + max(weight, 0.0) or 1.0)
    if graph.number_of_edges() == 0:
        return []
    partitions = list(nx.community.louvain_partitions(graph, weight="weight", seed=seed))
    levels = [partitions[0]] + ([partitions[-1]] if len(partitions) > 1 else [])
    groups: list[Group] = []
    seen: list[frozenset] = []
    for level, partition in enumerate(levels):
        for members in sorted(partition, key=lambda m: (-len(m), sorted(map(str, m)))):
            key = frozenset(members)
            if len(members) >= min_size and key not in seen:
                seen.append(key)
                groups.append(Group(level, sorted(members, key=str)))
    return groups


def listing(entities: list[KgEntity], relations: list[tuple[str, str, str]]) -> tuple[str, str]:
    ents = "\n".join(
        f"- {e.name} ({e.type.lower()}): {e.description}".rstrip(": ")
        for e in sorted(entities, key=lambda e: -e.mention_count)[:MAX_LISTED]
    )
    rels = "\n".join(f"- {s} {p} {t}" for s, p, t in relations[:MAX_LISTED]) or "(none)"
    return ents, rels


def plain_summary(
    entities: list[KgEntity], relations: list[tuple[str, str, str]]
) -> tuple[str, str]:
    top = sorted(entities, key=lambda e: (-e.mention_count, e.name))
    title = " / ".join(e.name for e in top[:3])[:200]
    names = ", ".join(e.name for e in top[:8])
    links = "; ".join(f"{s} {p} {t}" for s, p, t in relations[:6])
    summary = f"Main entities: {names}." + (f" Relations: {links}." if links else "")
    return title, summary[:900]


async def summarise(
    llm: LLM | None, entities: list[KgEntity], relations: list[tuple[str, str, str]]
) -> tuple[str, str, str]:
    """(title, summary, how) for one group: written by the model, or listed plainly."""
    if llm is not None:
        ents, rels = listing(entities, relations)
        try:
            response = await llm.complete(
                [
                    ChatMessage(
                        "user",
                        prompts.get("community_summary").render(entities=ents, relations=rels),
                    )
                ],
                temperature=0.2,
                max_tokens=300,
            )
            match = re.search(r"\{.*\}", response.text, re.DOTALL)
            data = json.loads(match.group(0)) if match else {}
            title, summary = (
                str(data.get("title", "")).strip(),
                str(data.get("summary", "")).strip(),
            )
            if title and summary:
                return title[:200], summary[:1500], "model"
        except (ProviderError, ValueError):
            pass
    title, summary = plain_summary(entities, relations)
    return title, summary, "listing"


async def rebuild_communities(
    session: AsyncSession, providers: Providers, collection: Collection, llm: LLM | None
) -> dict:
    """Recompute the collection's communities from its current graph."""
    cfg = GraphConfig.model_validate(collection.graph_config or {})
    removed_entities, removed_relations = await prune(session, collection.id)
    await refresh_counts(session, collection.id)
    await vectors.remove(providers, collection.id, [*removed_entities, *removed_relations])
    old = list(
        (
            await session.execute(
                select(KgCommunity.id).where(KgCommunity.collection_id == collection.id)
            )
        ).scalars()
    )
    await vectors.remove(providers, collection.id, old)
    await session.execute(delete(KgCommunity).where(KgCommunity.collection_id == collection.id))

    relations = list(
        (
            await session.execute(
                select(KgRelation).where(KgRelation.collection_id == collection.id)
            )
        ).scalars()
    )
    entities = {
        e.id: e
        for e in (
            await session.execute(select(KgEntity).where(KgEntity.collection_id == collection.id))
        ).scalars()
    }
    groups = detect(
        [(r.source_id, r.target_id, r.weight) for r in relations], min_size=cfg.min_community_size
    )
    by_entity: dict[uuid.UUID, list[KgRelation]] = defaultdict(list)
    for r in relations:
        by_entity[r.source_id].append(r)
        by_entity[r.target_id].append(r)

    gate = asyncio.Semaphore(SUMMARY_CONCURRENCY)
    biggest = sorted(range(len(groups)), key=lambda i: -len(groups[i].entity_ids))[
        :MAX_LLM_SUMMARIES
    ]

    async def one(i: int) -> KgCommunity:
        group = groups[i]
        members = {eid: entities[eid] for eid in group.entity_ids if eid in entities}
        inside = {
            r.id: r
            for eid in members
            for r in by_entity[eid]
            if r.source_id in members and r.target_id in members
        }
        triples = [
            (members[r.source_id].name, r.predicate, members[r.target_id].name)
            for r in sorted(inside.values(), key=lambda r: -r.weight)
        ]
        async with gate:
            title, summary, _ = await summarise(
                llm if i in biggest else None, list(members.values()), triples
            )
        return KgCommunity(
            id=uuid.uuid4(),
            collection_id=collection.id,
            level=group.level,
            title=title,
            summary=summary,
            entity_ids=[str(e) for e in members],
            size=len(members),
        )

    built = await asyncio.gather(*(one(i) for i in range(len(groups))))
    session.add_all(built)
    await session.flush()
    await vectors.upsert(
        providers,
        collection.id,
        collection.embed_model,
        collection.workspace_id,
        [
            (
                c.id,
                "community",
                f"{c.title}. {c.summary}",
                {"community_id": str(c.id), "level": c.level},
            )
            for c in built
        ],
    )
    counts = {"entities": len(entities), "relations": len(relations), "communities": len(built)}
    collection.graph_state = {
        **(collection.graph_state or {}),
        **counts,
        "stale": False,
        "status": "ready",
        "built_at": datetime.now(UTC).isoformat(),
    }
    return counts
