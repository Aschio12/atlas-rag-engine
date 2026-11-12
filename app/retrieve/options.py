"""What a caller can ask of retrieval. These models are the request's option groups and the
pipeline's configuration at once, so the API and the library can never disagree."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.retrieve.selfquery import SelfQueryOptions
from app.retrieve.transform import TransformOptions

Mode = Literal["dense", "sparse", "hybrid"]

MAX_TOP_K = 50
MIN_POOL = 10
MAX_POOL = 100


class FusionOptions(BaseModel):
    """How the dense and sparse rankings (and query variants) are merged (Phase 3.3)."""

    method: Literal["rrf", "weighted"] = "rrf"
    k: int = Field(60, ge=1, le=1000, description="RRF damping constant")
    graph_weight: float = Field(
        1.0, ge=0, le=10, description="Weight of the knowledge-graph ranking"
    )
    variant_weight: float = Field(
        1.0, ge=0, le=10, description="Weight of the extra searches from query transforms"
    )
    dense_weight: float = Field(1.0, ge=0, le=10)
    sparse_weight: float = Field(1.0, ge=0, le=10)

    @model_validator(mode="after")
    def _some_weight(self) -> FusionOptions:
        if self.dense_weight == 0 and self.sparse_weight == 0:
            raise ValueError("at least one of dense_weight and sparse_weight must be above 0")
        return self

    def weights(self) -> dict[str, float]:
        return {
            "dense": self.dense_weight,
            "sparse": self.sparse_weight,
            "graph": self.graph_weight,
        }


class GraphOptions(BaseModel):
    """Also find passages through the knowledge graph (Phase 5.7), fused with the other results."""

    enabled: bool = False
    mode: Literal["local", "global", "dual"] = Field(
        "dual",
        description="local: around the entities the question names. global: from community "
        "summaries. dual: both, with keywords split into specific and general (LightRAG style)",
    )
    hops: int = Field(1, ge=1, le=3, description="How far to walk from the matched entities")


class RerankOptions(BaseModel):
    """Re-score the best fused candidates with a cross-encoder (Phase 3.4)."""

    enabled: bool = False
    candidates: int = Field(
        50, ge=1, le=MAX_POOL, description="How many fused candidates the reranker reads"
    )


class ContextOptions(BaseModel):
    """Turn the best passages into the context an answer is written from (Phase 3.6)."""

    enabled: bool = False
    max_tokens: int = Field(3000, ge=200, le=32_000, description="Budget for the whole context")
    pool: int = Field(20, ge=1, le=MAX_POOL, description="Best passages considered")
    parent_expansion: bool = Field(
        True, description="Give a child chunk its whole parent section (parent-child collections)"
    )
    neighbors: int = Field(0, ge=0, le=3, description="Chunks added before and after each passage")
    dedupe: bool = True
    dedupe_threshold: float = Field(0.9, ge=0.5, le=1.0, description="Word-shingle similarity")
    mmr: bool = Field(True, description="Prefer passages that add something new")
    mmr_lambda: float = Field(0.7, ge=0, le=1, description="1 = pure relevance, 0 = pure diversity")
    order: Literal["edges", "relevance", "document"] = Field(
        "edges", description="edges puts the best passages first and last (lost in the middle)"
    )


class RetrievalOptions(BaseModel):
    mode: Mode = "hybrid"
    top_k: int = Field(10, ge=1, le=MAX_TOP_K)
    pool: int = Field(
        50, ge=MIN_POOL, le=MAX_POOL, description="Candidates taken from each channel"
    )
    min_score: float | None = Field(
        None, ge=-1, le=1, description="Dense mode only: drop passages less similar than this"
    )
    fusion: FusionOptions = Field(default_factory=FusionOptions)
    graph: GraphOptions = Field(default_factory=GraphOptions)
    rerank: RerankOptions = Field(default_factory=RerankOptions)
    transforms: TransformOptions = Field(default_factory=TransformOptions)
    self_query: SelfQueryOptions = Field(default_factory=SelfQueryOptions)
    context: ContextOptions = Field(default_factory=ContextOptions)

    @model_validator(mode="after")
    def _consistent(self) -> RetrievalOptions:
        if self.min_score is not None and self.mode != "dense":
            raise ValueError(
                "min_score is a cosine similarity, so it only applies when mode is 'dense'"
            )
        return self
