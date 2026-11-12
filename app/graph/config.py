"""Per-collection knowledge graph settings (Phase 5.6), validated once and stored with the
collection like the chunking and enrichment settings."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GraphConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(False, description="Extract entities and relations while ingesting")
    extractor: Literal["auto", "llm", "heuristic"] = Field(
        "auto",
        description="llm reads each chunk with the model; heuristic uses capitalised phrases and "
        "co-occurrence (free, rough); auto picks llm unless the provider is the fake one",
    )
    max_chunks: int = Field(300, ge=1, le=5000, description="Cost cap per document")
    max_entities_per_chunk: int = Field(12, ge=1, le=40)
    concurrency: int = Field(4, ge=1, le=16)
    communities: bool = Field(True, description="Cluster entities and summarise the clusters")
    min_community_size: int = Field(3, ge=2, le=50)
    min_similarity: float = Field(
        0.25,
        ge=0,
        le=1,
        description="Entities, relations and communities less similar to the question than this "
        "are not used as starting points (so an unrelated question finds nothing, not the "
        "nearest thing)",
    )
