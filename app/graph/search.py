"""Graph retrieval (Phase 5.7): finding passages through the entities and relations that connect
them, for questions plain similarity search answers badly ("how is X related to Y?", "what does
the team that owns X work on?", "what are the main themes?").

* **local** search starts from the entities the question names (matched by embedding and by name),
  walks their neighbourhood a hop or two through the relations, and collects the chunks that
  mention those entities or state those relations, scored by how close they are to the question.
* **global** search starts from the community summaries nearest the question and collects each
  community's best-evidenced chunks, so a broad question reaches the parts of the corpus about the
  topic even when no single passage mentions it.
* **dual** search is LightRAG's idea: split the question into *low-level* keywords (specific
  entities) and *high-level* keywords (themes and relationships), match the first against entities
  and the second against relations and communities, and merge what both find.

The result is a set of chunks with scores and reasons, plus the entities, relations and communities
that led there (for the trace). The pipeline fuses these chunks with the dense and sparse results.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Collection,
    KgCommunity,
    KgEntity,
    KgEvidence,
    KgMention,
    KgRelation,
)
from app.generate import prompts
from app.generate.confidence import content_terms
from app.graph import vectors
from app.graph.config import GraphConfig
from app.graph.resolve import normalize
from app.providers.base import LLM, ChatMessage
from app.providers.errors import ProviderError
from app.providers.registry import Providers

NEIGHBOUR_DECAY = 0.5  # an entity one hop away counts half as much as one the question names
MAX_NEIGHBOURS = 12  # per hop, strongest relations first
NAME_MATCH_SCORE = 0.9
CHUNKS_PER_COMMUNITY = 3


@dataclass
class GraphHit:
    chunk_id: uuid.UUID
    score: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class GraphResult:
    chunks: list[GraphHit] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    communities: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def heuristic_keywords(question: str) -> tuple[list[str], list[str]]:
    """Low-level (capitalised names, quoted terms) and high-level (the other key words) keywords."""
    low = re.findall(r"\"([^\"]+)\"|\b([A-Z][\w&-]*(?:\s+[A-Z][\w&-]*)*)", question)
    names = [a or b for a, b in low if (a or b)]
    low_level = [n for n in dict.fromkeys(names) if content_terms(n)][:6]
    taken = {w.casefold() for n in low_level for w in n.split()}
    high = [
        t
        for t in dict.fromkeys(re.findall(r"[\w'-]+", question))
        if content_terms(t) and t.casefold() not in taken
    ]
    return low_level, high[:6]


def real_keywords(value: object) -> list[str]:
    """The usable keywords in a model's list: strings with some letters in them (not the "..."
    of the example in the prompt), at most six."""
    if not isinstance(value, list):
        return []
    words = (" ".join(x.split()) for x in value if isinstance(x, str))
    return [w for w in dict.fromkeys(words) if any(c.isalnum() for c in w)][:6]


async def dual_keywords(llm: LLM | None, question: str) -> tuple[list[str], list[str], str]:
    if llm is not None:
        try:
            response = await llm.complete(
                [ChatMessage("user", prompts.get("keywords").render(question=question))],
                temperature=0.0,
                max_tokens=200,
            )
            match = re.search(r"\{.*\}", response.text, re.DOTALL)
            data = json.loads(match.group(0)) if match else {}
            low = real_keywords(data.get("low_level"))
            high = real_keywords(data.get("high_level"))
            if low or high:
                return low, high, "model"
        except (ProviderError, ValueError, AttributeError):
            pass
    low, high = heuristic_keywords(question)
    return low, high, "heuristic"


class GraphSearch:
    def __init__(self, session: AsyncSession, providers: Providers):
        self._session = session
        self._providers = providers

    # -- finding the starting points --------------------------------------------------------------

    async def _embed(self, collection: Collection, text: str) -> list[float]:
        (vector,) = await self._providers.embedder_for(collection.embed_model).embed([text[:2000]])
        return vector

    async def _points(self, collection: Collection, text: str, kind: str, limit: int):
        found = await self._providers.vector_store.search(
            vectors.graph_collection(collection.id),
            await self._embed(collection, text),
            limit,
            filters={"kind": kind, "collection_id": str(collection.id)},
        )
        floor = GraphConfig.model_validate(collection.graph_config or {}).min_similarity
        return [p for p in found if p.score >= floor]

    async def seed_entities(
        self, collection: Collection, text: str, limit: int = 6
    ) -> dict[uuid.UUID, float]:
        """Entities the text is about: nearest by meaning, plus those whose names it contains."""
        scores: dict[uuid.UUID, float] = {}
        for point in await self._points(collection, text, "entity", limit):
            try:
                scores[uuid.UUID(point.payload["entity_id"])] = max(0.0, point.score)
            except (KeyError, ValueError):
                continue
        words = {w for w in normalize(text).split() if content_terms(w)}
        if words:
            like = [KgEntity.norm.like(f"%{w}%") for w in sorted(words)[:8]]
            rows = await self._session.execute(
                select(KgEntity)
                .where(KgEntity.collection_id == collection.id, or_(*like))
                .limit(200)
            )
            for entity in rows.scalars():
                tokens = set(entity.norm.split())
                if tokens and tokens <= words | {w for w in tokens if w in normalize(text)}:
                    scores[entity.id] = max(scores.get(entity.id, 0.0), NAME_MATCH_SCORE)
        return dict(sorted(scores.items(), key=lambda kv: -kv[1])[: limit + 4])

    # -- local ---------------------------------------------------------------------------------

    async def local(
        self, collection: Collection, seeds: dict[uuid.UUID, float], hops: int, limit: int
    ) -> GraphResult:
        result = GraphResult()
        if not seeds:
            result.notes.append("no entity matched the question")
            return result
        entity_score = dict(seeds)
        frontier = dict(seeds)
        relation_score: dict[uuid.UUID, float] = {}
        relations: dict[uuid.UUID, KgRelation] = {}
        for _ in range(hops):
            rows = (
                await self._session.execute(
                    select(KgRelation).where(
                        KgRelation.collection_id == collection.id,
                        or_(KgRelation.source_id.in_(frontier), KgRelation.target_id.in_(frontier)),
                    )
                )
            ).scalars()
            candidates = sorted(rows, key=lambda r: -r.weight)[
                : MAX_NEIGHBOURS * max(len(frontier), 1)
            ]
            nxt: dict[uuid.UUID, float] = {}
            for r in candidates:
                parent = max(frontier.get(r.source_id, 0.0), frontier.get(r.target_id, 0.0))
                strength = parent * (0.5 + 0.5 * min(r.weight, 5) / 5)
                relation_score[r.id] = max(relation_score.get(r.id, 0.0), strength)
                relations[r.id] = r
                for end in (r.source_id, r.target_id):
                    if end not in entity_score:
                        nxt[end] = max(nxt.get(end, 0.0), parent * NEIGHBOUR_DECAY)
            entity_score.update(nxt)
            frontier = nxt
            if not frontier:
                break
        names = {
            e.id: e
            for e in (
                await self._session.execute(select(KgEntity).where(KgEntity.id.in_(entity_score)))
            ).scalars()
        }
        chunk_score: dict[uuid.UUID, float] = defaultdict(float)
        why: dict[uuid.UUID, list[tuple[int, str]]] = defaultdict(list)  # (priority, text)
        mentions = await self._session.execute(
            select(KgMention).where(KgMention.entity_id.in_(entity_score))
        )
        for m in mentions.scalars():
            chunk_score[m.chunk_id] += entity_score[m.entity_id]
            if m.entity_id in names:
                seed = m.entity_id in seeds
                label = "names" if seed else "mentions a neighbour,"
                why[m.chunk_id].append((0 if seed else 2, f"{label} {names[m.entity_id].name!r}"))
        evidence = await self._session.execute(
            select(KgEvidence).where(KgEvidence.relation_id.in_(relation_score))
        )
        for ev in evidence.scalars():
            r = relations[ev.relation_id]
            chunk_score[ev.chunk_id] += relation_score[ev.relation_id]
            src, tgt = names.get(r.source_id), names.get(r.target_id)
            if src and tgt:
                why[ev.chunk_id].append((1, f"states {src.name} {r.predicate} {tgt.name}"))
        top = sorted(chunk_score.items(), key=lambda kv: (-kv[1], str(kv[0])))[:limit]
        result.chunks = [
            GraphHit(cid, score, [text for _, text in sorted(why[cid], key=lambda w: w[0])][:4])
            for cid, score in top
        ]
        result.entities = [
            {
                "id": str(i),
                "name": names[i].name,
                "type": names[i].type,
                "score": round(s, 4),
                "seed": i in seeds,
            }
            for i, s in sorted(entity_score.items(), key=lambda kv: -kv[1])
            if i in names
        ][:20]
        result.relations = [
            {
                "id": str(r.id),
                "source": names[r.source_id].name,
                "predicate": r.predicate,
                "target": names[r.target_id].name,
                "weight": r.weight,
                "score": round(relation_score[r.id], 4),
            }
            for r in sorted(relations.values(), key=lambda r: -relation_score[r.id])
            if r.source_id in names and r.target_id in names
        ][:20]
        return result

    # -- global and relation search ----------------------------------------------------------------

    async def _chunks_of_entities(
        self, entity_ids: list[uuid.UUID], per_group: int
    ) -> list[tuple[uuid.UUID, float]]:
        """The chunks that mention the most of the given entities."""
        counts: dict[uuid.UUID, int] = defaultdict(int)
        rows = await self._session.execute(
            select(KgMention.chunk_id).where(KgMention.entity_id.in_(entity_ids))
        )
        for (chunk_id,) in rows.all():
            counts[chunk_id] += 1
        best = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[:per_group]
        top = max((n for _, n in best), default=1)
        return [(cid, n / top) for cid, n in best]

    async def global_(
        self, collection: Collection, text: str, limit: int, communities: int = 4
    ) -> GraphResult:
        result = GraphResult()
        points = await self._points(collection, text, "community", communities)
        if not points:
            result.notes.append("the graph has no communities yet (build them first)")
            return result
        chunk_score: dict[uuid.UUID, float] = defaultdict(float)
        why: dict[uuid.UUID, list[str]] = defaultdict(list)
        for point in points:
            try:
                community = await self._session.get(
                    KgCommunity, uuid.UUID(point.payload["community_id"])
                )
            except (KeyError, ValueError):
                community = None
            if community is None:
                continue
            result.communities.append(
                {
                    "id": str(community.id),
                    "title": community.title,
                    "summary": community.summary,
                    "size": community.size,
                    "level": community.level,
                    "score": round(point.score, 4),
                }
            )
            ids = [uuid.UUID(e) for e in community.entity_ids]
            for chunk_id, share in await self._chunks_of_entities(ids, CHUNKS_PER_COMMUNITY):
                chunk_score[chunk_id] += max(point.score, 0.0) * (0.5 + 0.5 * share)
                if len(why[chunk_id]) < 2:
                    why[chunk_id].append(f"covers the topic {community.title!r}")
        top = sorted(chunk_score.items(), key=lambda kv: (-kv[1], str(kv[0])))[:limit]
        result.chunks = [GraphHit(cid, s, why[cid]) for cid, s in top]
        return result

    async def relations_(self, collection: Collection, text: str, limit: int) -> GraphResult:
        """Chunks that state relations matching the text (the high-level half of dual search)."""
        result = GraphResult()
        chunk_score: dict[uuid.UUID, float] = defaultdict(float)
        why: dict[uuid.UUID, list[str]] = defaultdict(list)
        for point in await self._points(collection, text, "relation", 8):
            try:
                rid = uuid.UUID(point.payload["relation_id"])
            except (KeyError, ValueError):
                continue
            evidence = await self._session.execute(
                select(KgEvidence.chunk_id).where(KgEvidence.relation_id == rid)
            )
            for (chunk_id,) in evidence.all():
                chunk_score[chunk_id] += max(point.score, 0.0)
                if len(why[chunk_id]) < 2:
                    why[chunk_id].append(f"states: {point.payload.get('text', '')[:100]}")
            result.relations.append(
                {
                    "id": str(rid),
                    "text": point.payload.get("text", ""),
                    "score": round(point.score, 4),
                }
            )
        top = sorted(chunk_score.items(), key=lambda kv: (-kv[1], str(kv[0])))[:limit]
        result.chunks = [GraphHit(cid, s, why[cid]) for cid, s in top]
        return result

    # -- the three modes -----------------------------------------------------------------------

    async def search(
        self,
        query: str,
        collection: Collection,
        mode: str = "dual",
        *,
        hops: int = 1,
        limit: int = 20,
        llm: LLM | None = None,
    ) -> GraphResult:
        if mode == "local":
            return await self.local(
                collection, await self.seed_entities(collection, query), hops, limit
            )
        if mode == "global":
            return await self.global_(collection, query, limit)
        low, high, how = await dual_keywords(llm, query)
        local = await self.local(
            collection, await self.seed_entities(collection, " ".join(low) or query), hops, limit
        )
        theme = " ".join(high) or query
        merged: dict[uuid.UUID, GraphHit] = {
            h.chunk_id: GraphHit(h.chunk_id, h.score, list(h.reasons)) for h in local.chunks
        }
        high_level = [
            await self.relations_(collection, theme, limit),
            await self.global_(collection, theme, limit),
        ]
        for part in high_level:
            for h in part.chunks:
                if h.chunk_id in merged:
                    merged[h.chunk_id].score += h.score
                    merged[h.chunk_id].reasons += h.reasons[:1]
                else:
                    merged[h.chunk_id] = GraphHit(h.chunk_id, h.score, list(h.reasons))
        result = GraphResult(
            chunks=sorted(merged.values(), key=lambda h: (-h.score, str(h.chunk_id)))[:limit],
            entities=local.entities,
            relations=[*local.relations, *high_level[0].relations],
            communities=high_level[1].communities,
            notes=[
                f"keywords ({how}): specific={low}, general={high}",
                *local.notes,
                *high_level[1].notes,
            ],
        )
        return result
