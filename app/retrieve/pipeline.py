"""The retrieval pipeline: query in, ranked passages and a trace out (Phase 3).

    query -> transforms -> channels (dense, sparse; one pair per query variant)
          -> resolve against the database -> fuse -> rerank -> hits

Each stage records what it did in the trace, and every hit carries the score each stage gave it
and the reasons it is where it is.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Collection
from app.graph.config import GraphConfig
from app.graph.search import GraphSearch
from app.ingest.vectors import vector_collection
from app.providers.base import ScoredPoint
from app.providers.errors import ProviderError
from app.providers.registry import Providers
from app.retrieve.candidates import Candidate, fetch_size, search_dense, search_sparse
from app.retrieve.catalogue import build_catalogue
from app.retrieve.context import ContextAssembler
from app.retrieve.filters import MetadataFilter, compile_filters
from app.retrieve.fusion import Fused, reciprocal_rank_fusion, weighted_fusion
from app.retrieve.hits import build_hit, matched_terms
from app.retrieve.options import RetrievalOptions
from app.retrieve.rerank import RerankUnavailable, rerank_hits
from app.retrieve.resolve import Row, chunk_id_of, load_rows, resolve
from app.retrieve.selfquery import infer_filters
from app.retrieve.transform import (
    QueryTransformer,
    TransformResult,
    Turn,
    Variant,
    apply_expansions,
    apply_rewrite,
)
from app.retrieve.types import SNAPSHOT_SIZE, Hit, RetrievalResult, RetrievalTrace
from app.storage import BlobStore


@dataclass(frozen=True)
class Job:
    """One search: a kind of channel run with one piece of query text."""

    label: str  # "dense", "sparse", "dense[hyde]", "sparse[multi_query:2]"
    kind: str  # "dense" | "sparse"
    text: str
    variant: str | None = None  # None for the main query


@dataclass
class Channel:
    job: Job
    candidates: list[Candidate]  # servable, one per chunk, best first
    notes: dict[uuid.UUID, list[str]] = field(default_factory=dict)  # why, per chunk (graph)

    @property
    def label(self) -> str:
        return self.job.label

    @property
    def kind(self) -> str:
        return self.job.kind

    @property
    def by_chunk(self) -> dict[uuid.UUID, tuple[int, Candidate]]:
        return {chunk_id_of(c.point): (rank, c) for rank, c in enumerate(self.candidates, start=1)}


def today() -> date:
    """Today in UTC (a function so tests can pin it)."""
    return datetime.now(UTC).date()


def _needs_llm(options: RetrievalOptions) -> bool:
    return options.transforms.any or options.self_query.enabled


def make_jobs(primary: str, variants: list[Variant], mode: str) -> list[Job]:
    kinds = ["dense", "sparse"] if mode == "hybrid" else [mode]
    jobs = [Job(kind, kind, primary) for kind in kinds]
    for v in variants:
        for kind in v.kinds:
            if kind in kinds:
                jobs.append(Job(f"{kind}[{v.label}]", kind, v.text, v.label))
    return jobs


class RetrievalPipeline:
    def __init__(self, session: AsyncSession, providers: Providers, blobs: BlobStore | None = None):
        self._session = session
        self._providers = providers
        self._blobs = blobs  # lets context assembly merge chunks that a blank gap separates

    async def run(
        self,
        query: str,
        workspace_id: uuid.UUID,
        collections: list[Collection],
        options: RetrievalOptions | None = None,
        filters: list[MetadataFilter] | None = None,
        history: list[Turn] | None = None,
    ) -> RetrievalResult:
        if any(c.workspace_id != workspace_id for c in collections):
            raise ValueError("every searched collection must belong to the workspace")
        options = options or RetrievalOptions()
        explicit = filters or []
        metadata = compile_filters(explicit)
        reranker = self._providers.reranker if options.rerank.enabled else None
        if options.rerank.enabled and reranker is None:
            raise RerankUnavailable("Reranking was requested but RERANK_PROVIDER is not set")
        trace = RetrievalTrace(query, options=options.model_dump(mode="json"))
        warnings: list[str] = []

        started = time.perf_counter()
        trace.add(
            "scope",
            started,
            workspace_id=str(workspace_id),
            mode=options.mode,
            collections=[
                {"id": str(c.id), "name": c.name, "model": c.embed_model} for c in collections
            ],
            filters=list(metadata.summary),
        )
        if not collections:
            return RetrievalResult([], trace)

        # 1. make the question stand alone, 2. read filters out of it, 3. add extra searches
        text = query
        tf = QueryTransformer(self._providers.llm) if _needs_llm(options) else None
        if options.transforms.rewrite:
            text = await self._rewrite(tf, query, history or [], options, trace, warnings)
        search_text, inferred = text, []
        if options.self_query.enabled:
            search_text, inferred = await self._self_query(
                text, workspace_id, collections, explicit, trace, warnings
            )
        variants: list[Variant] = []
        if options.transforms.expansions:
            variants = await self._expand(tf, search_text, options, trace, warnings)

        full = compile_filters([*explicit, *inferred]) if inferred else metadata
        ranked = await self._retrieve(
            search_text,
            variants,
            workspace_id,
            collections,
            full,
            options,
            reranker,
            trace,
            warnings,
        )
        if not ranked and inferred and options.self_query.fallback:
            shown = ", ".join(f"{c.field} {c.op} {c.value!r}" for c in inferred)
            warnings.append(
                f"No passages matched the inferred filters ({shown}); searched without them"
            )
            trace.add(
                "self_query_fallback", time.perf_counter(), dropped=[c.field for c in inferred]
            )
            inferred = []
            ranked = await self._retrieve(
                text,
                variants,
                workspace_id,
                collections,
                metadata,
                options,
                reranker,
                trace,
                warnings,
            )

        hits = ranked[: options.top_k]
        for hit in ranked:
            trace.remember(
                hit.chunk_id,
                title=hit.title,
                page=hit.page,
                heading_path=hit.heading_path,
                text=hit.text,
            )
        trace.add(
            "result",
            time.perf_counter(),
            returned=len(hits),
            hits=[
                {"chunk_id": str(h.chunk_id), "rank": h.rank, "score": h.score, "scores": h.scores}
                for h in hits
            ],
        )
        context = None
        if options.context.enabled:
            started = time.perf_counter()
            assembler = ContextAssembler(self._session, self._providers.vector_store, self._blobs)
            context, details = await assembler.assemble(ranked, options.context)
            trace.add("context", started, **details)
        return RetrievalResult(hits, trace, warnings, context, inferred)

    # -- stages ------------------------------------------------------------------------------

    async def _rewrite(self, tf, query, history, options, trace, warnings) -> str:
        started = time.perf_counter()
        result = TransformResult(primary=query)
        await apply_rewrite(tf, result, history, options.transforms)
        warnings.extend(result.warnings)
        trace.add(
            "rewrite",
            started,
            original=query,
            rewritten=result.primary,
            skipped=result.skipped,
            took_ms=result.took_ms,
        )
        return result.primary

    async def _self_query(self, text, workspace_id, collections, explicit, trace, warnings):
        started = time.perf_counter()
        catalogue = await build_catalogue(self._session, workspace_id, [c.id for c in collections])
        result = await infer_filters(self._providers.llm, text, catalogue, explicit, today=today())
        warnings.extend(result.warnings)
        trace.add(
            "self_query",
            started,
            original=text,
            query=result.query,
            inferred=[f"{c.field} {c.op} {c.value!r}" for c in result.conditions],
            rejected=result.rejected,
            tokens={
                "prompt": result.usage.prompt_tokens,
                "completion": result.usage.completion_tokens,
            },
        )
        return result.query, result.conditions

    async def _expand(self, tf, text, options, trace, warnings) -> list[Variant]:
        started = time.perf_counter()
        result = TransformResult(primary=text)
        calls_before = tf.calls
        await apply_expansions(tf, result, options.transforms, mode=options.mode)
        warnings.extend(result.warnings)
        trace.add(
            "transform",
            started,
            enabled=sorted(
                k
                for k, v in options.transforms.model_dump().items()
                if v is True and k != "rewrite"
            ),
            primary=text,
            variants=[
                {"label": v.label, "text": v.text, "channels": list(v.kinds)}
                for v in result.variants
            ],
            skipped=result.skipped,
            llm_calls=tf.calls - calls_before,
            took_ms=result.took_ms,
        )
        return result.variants

    async def _retrieve(
        self,
        text,
        variants,
        workspace_id,
        collections,
        metadata,
        options,
        reranker,
        trace,
        warnings,
    ) -> list[Hit]:
        """Search, fuse and rerank: the ranked candidates, best first, ranks numbered."""
        jobs = make_jobs(text, variants, options.mode)
        channels, rows = await self._search(
            jobs, workspace_id, collections, metadata, options, trace
        )
        window = options.top_k
        if reranker is not None:
            window = max(window, options.rerank.candidates)
        if options.context.enabled:
            window = max(window, options.context.pool)
        ranked = self._rank(channels, rows, options, trace, window)
        if reranker is not None:
            ranked = await self._rerank(reranker, text, ranked, trace, warnings)
        for rank, hit in enumerate(ranked, start=1):
            hit.rank = rank
        return ranked

    async def _search(self, jobs, workspace_id, collections, metadata, options, trace):
        store = self._providers.vector_store
        limit = fetch_size(options.pool)
        models = sorted({c.embed_model for c in collections})

        vectors: dict[tuple[str, str], list[float]] = {}  # (model, text) -> vector
        dense_texts = list(dict.fromkeys(j.text for j in jobs if j.kind == "dense"))
        if dense_texts:
            started = time.perf_counter()
            batches = await asyncio.gather(  # one batch per embedding model, side by side
                *(self._providers.embed_query(model, dense_texts) for model in models)
            )
            for model, embedded in zip(models, batches, strict=True):
                vectors.update({(model, t): v for t, v in zip(dense_texts, embedded, strict=True)})
            trace.add("embed_query", started, models=models, texts=len(dense_texts))

        async def search(job: Job) -> list[Candidate]:
            if job.kind == "dense":
                per_model = {m: vectors[(m, job.text)] for m in models}
                return await search_dense(
                    store, collections, per_model, workspace_id, metadata, limit
                )
            return await search_sparse(store, collections, job.text, workspace_id, metadata, limit)

        started = time.perf_counter()
        found = await asyncio.gather(*(search(j) for j in jobs))
        # similarity is comparable across collections only for one model (dense) or one
        # collection (sparse: each has its own term statistics)
        comparable = {"dense": len(models) == 1, "sparse": len(collections) == 1}
        extra: dict[str, dict] = {}
        for job, candidates in zip(jobs, found, strict=True):
            details = {
                "points_found": len(candidates),
                "fetched_per_collection": limit,
                "comparable_scores": comparable[job.kind],
            }
            if job.variant is None:
                trace.add(f"{job.kind}_search", started, **details)
            else:
                extra[job.label] = {"query": job.text, **details}
        if extra:
            trace.add("variant_search", started, channels=extra)

        graph_hits = await self._graph_hits(
            jobs[0].text, collections, metadata, workspace_id, options, trace, vectors, models
        )
        started = time.perf_counter()
        rows = await load_rows(
            self._session,
            {i for cs in found for c in cs if (i := chunk_id_of(c.point))}
            | {h.chunk_id for _, h in graph_hits},
        )
        channels: list[Channel] = []
        totals = {"missing": 0, "stale": 0, "folded_into_chunk": 0, "below_min_score": 0}
        per_channel: dict[str, dict[str, int]] = {}
        for job, candidates in zip(jobs, found, strict=True):
            kept, stats = resolve(candidates, rows)
            stats["below_min_score"] = 0
            if options.min_score is not None and job.kind == "dense":
                above = [c for c in kept if c.point.score >= options.min_score]
                stats["below_min_score"] = len(kept) - len(above)
                kept = above
            kept = kept[: options.pool]
            channels.append(Channel(job, kept))
            top = []
            for rank, cand in enumerate(kept[:SNAPSHOT_SIZE], start=1):
                chunk_id = chunk_id_of(cand.point)
                _remember(trace, chunk_id, rows)
                top.append(
                    {
                        "chunk_id": str(chunk_id),
                        "rank": rank,
                        "score": cand.point.score,
                        "via": cand.point.payload.get("kind", "chunk"),
                    }
                )
            per_channel[job.label] = {**stats, "kept": len(kept), "top": top}
            for key in totals:
                totals[key] += stats[key]
        if graph_hits:
            candidates, notes = [], {}
            for col, hit in graph_hits:
                row = rows.get(hit.chunk_id)
                if row is None:
                    continue
                version = ((row[1].meta or {}).get("indexing") or {}).get("version")
                payload = {"chunk_id": str(hit.chunk_id), "kind": "chunk", "index_version": version}
                candidates.append(
                    Candidate(ScoredPoint(str(hit.chunk_id), hit.score, payload), col)
                )
                notes[hit.chunk_id] = hit.reasons
            candidates.sort(key=lambda c: (-c.point.score, c.point.id))
            kept, stats = resolve(candidates, rows)
            stats["below_min_score"] = 0
            kept = kept[: options.pool]
            job = Job("graph", "graph", jobs[0].text)
            channels.append(Channel(job, kept, notes))
            top = []
            for rank, cand in enumerate(kept[:SNAPSHOT_SIZE], start=1):
                chunk_id = chunk_id_of(cand.point)
                _remember(trace, chunk_id, rows)
                top.append(
                    {
                        "chunk_id": str(chunk_id),
                        "rank": rank,
                        "score": cand.point.score,
                        "via": "graph",
                    }
                )
            per_channel["graph"] = {**stats, "kept": len(kept), "top": top}
            for key in totals:
                totals[key] += stats[key]
        trace.add("resolve", started, channels=per_channel, **totals)
        return channels, rows

    async def _graph_hits(
        self, text, collections, metadata, workspace_id, options, trace, vectors, models
    ):
        """Passages the knowledge graph points to, for the collections that have one, limited to
        what the request's metadata filters allow."""
        if not options.graph.enabled:
            return []
        started = time.perf_counter()
        search = GraphSearch(self._session, self._providers)
        llm = self._providers.llm if options.graph.mode == "dual" else None
        out: list[tuple] = []
        details: dict = {}
        for col in collections:
            if not GraphConfig.model_validate(col.graph_config or {}).enabled:
                continue
            result = await search.search(
                text, col, options.graph.mode, hops=options.graph.hops, limit=options.pool, llm=llm
            )
            hits = result.chunks
            if metadata and hits:
                vector = vectors.get((col.embed_model, text))
                if vector is None:
                    (vector,) = await self._providers.embedder_for(col.embed_model).embed([text])
                allowed = await self._providers.vector_store.search(
                    vector_collection(col.id),
                    vector,
                    len(hits) * 3,
                    filters={
                        **metadata.filters,
                        "workspace_id": str(workspace_id),
                        "collection_id": str(col.id),
                        "chunk_id": [str(h.chunk_id) for h in hits],
                    },
                    exclude=metadata.exclude or None,
                )
                ok = {p.payload.get("chunk_id") for p in allowed}
                hits = [h for h in hits if str(h.chunk_id) in ok]
            details[str(col.id)] = {
                "chunks": len(hits),
                "entities": result.entities[:8],
                "relations": result.relations[:8],
                "communities": [
                    {"title": c["title"], "score": c["score"]} for c in result.communities[:4]
                ],
                "notes": result.notes,
            }
            out += [(col, h) for h in hits]
        trace.add("graph_search", started, mode=options.graph.mode, collections=details)
        return out

    def _rank(
        self,
        channels: list[Channel],
        rows: dict[uuid.UUID, Row],
        options: RetrievalOptions,
        trace: RetrievalTrace,
        window: int,
    ) -> list[Hit]:
        maps = {c.label: c.by_chunk for c in channels}
        fused: list[Fused] | None = None
        fusion = options.fusion
        if len(channels) > 1:
            started = time.perf_counter()
            weights = {
                c.label: fusion.weights()[c.kind]
                * (fusion.variant_weight if c.job.variant else 1.0)
                for c in channels
            }
            if fusion.method == "rrf":
                fused = reciprocal_rank_fusion(
                    {c.label: list(maps[c.label]) for c in channels}, k=fusion.k, weights=weights
                )
            else:
                scored = {
                    c.label: {i: cand.point.score for i, (_, cand) in maps[c.label].items()}
                    for c in channels
                }
                fused = weighted_fusion(scored, weights=weights)
            trace.add(
                "fusion",
                started,
                method=fusion.method,
                k=fusion.k if fusion.method == "rrf" else None,
                weights=weights,
                list_sizes={c.label: len(c.candidates) for c in channels},
                found_by_several_channels=sum(1 for f in fused if len(f.ranks) > 1),
                fused=len(fused),
                top=[
                    {
                        "chunk_id": str(f.key),
                        "rank": rank,
                        "score": f.score,
                        "ranks": dict(f.ranks),
                        "contributions": {k: round(v, 6) for k, v in f.contributions.items()},
                    }
                    for rank, f in enumerate(fused[:SNAPSHOT_SIZE], start=1)
                ],
            )
            for f in fused[:SNAPSHOT_SIZE]:
                _remember(trace, f.key, rows)
            order = [(f.key, f.score, f) for f in fused]
        else:
            (only,) = channels
            order = [(i, cand.point.score, None) for i, (_, cand) in only.by_chunk.items()]

        hits: list[Hit] = []
        for chunk_id, score, f in order[:window]:
            chunk, doc = rows[chunk_id]
            present = [(c, maps[c.label][chunk_id]) for c in channels if chunk_id in maps[c.label]]
            scores = {c.label: cand.point.score for c, (_, cand) in present}
            reasons = [_channel_reason(c, rank, cand, chunk) for c, (rank, cand) in present]
            if f is not None:
                scores[fusion.method] = f.score
                reasons.append(_fusion_reason(fusion.method, f))
            dense = [cand for c, (_, cand) in present if c.kind == "dense"]
            best = dense[0] if dense else present[0][1][1]
            hits.append(
                build_hit(
                    chunk,
                    doc,
                    rank=len(hits) + 1,
                    score=score,
                    best=best,
                    scores=scores,
                    reasons=reasons,
                )
            )
        return hits

    async def _rerank(self, reranker, query, hits, trace, warnings) -> list[Hit]:
        started = time.perf_counter()
        try:
            outcome = await rerank_hits(reranker, self._providers.rerank_cache, query, hits)
        except ProviderError as exc:
            # Reranking sharpens the order but is not needed to answer: serve the fused order
            # and say so, rather than fail the whole search.
            warnings.append(f"Reranking failed ({exc}); results are in fused order")
            trace.add("rerank", started, failed=True, error=str(exc), candidates=len(hits))
            return hits
        trace.add("rerank", started, **outcome.details)
        return outcome.hits


def _remember(trace: RetrievalTrace, chunk_id: uuid.UUID, rows: dict[uuid.UUID, Row]) -> None:
    chunk, doc = rows[chunk_id]
    trace.remember(
        chunk_id,
        title=doc.title,
        page=chunk.page,
        heading_path=(chunk.meta or {}).get("heading_path", []),
        text=chunk.text,
    )


def _channel_reason(channel: Channel, rank: int, cand: Candidate, chunk) -> str:
    if channel.kind == "graph":
        why = "; ".join(channel.notes.get(chunk_id_of(cand.point), [])[:3])
        return f"graph: score {cand.point.score:.3f} (rank {rank})" + (f"; {why}" if why else "")
    via = f" for {channel.job.text[:80]!r}" if channel.job.variant else ""
    if channel.kind == "dense":
        return f"{channel.label}: cosine similarity {cand.point.score:.4f} (rank {rank}){via}"
    shared = matched_terms(channel.job.text, chunk)
    terms_note = f"; matched terms: {', '.join(shared)}" if shared else ""
    return f"{channel.label}: BM25 score {cand.point.score:.4f} (rank {rank}){via}{terms_note}"


def _fusion_reason(method: str, f: Fused) -> str:
    ranks = ", ".join(f"{name} #{rank}" for name, rank in f.ranks.items())
    label = "reciprocal rank fusion" if method == "rrf" else "weighted fusion"
    return f"{label}: {ranks} -> {f.score:.4f}"
