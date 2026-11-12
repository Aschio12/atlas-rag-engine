"""One configuration to evaluate (Phase 6.4): how to chunk, retrieve, rerank and answer.

A configuration file (YAML or JSON) names everything that varies between rows of the ablation
table, and nothing else:

    name: hybrid-rerank
    chunking_strategy: recursive
    chunking: {target_tokens: 128, overlap_tokens: 16, max_tokens: 256}
    retrieval: {mode: hybrid, top_k: 8, rerank: {enabled: true}}
    answer: {strategy: simple, judge: lexical}

Chunking is a property of how a collection was indexed, so it can only be varied when the run
builds its own collection from a corpus (`atlas eval run --suite`). A run against an existing
workspace uses the chunking it already has and rejects a config that asks for another.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.agents.options import AgentOptions
from app.db.models import ChunkingStrategy
from app.ingest.chunking.config import ChunkingConfig
from app.retrieve.options import RetrievalOptions

DEFAULT_KS = (1, 3, 5, 10)


class AnswerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(True, description="Also generate answers (false: retrieval metrics only)")
    strategy: Literal["simple", "auto", "agent"] = "simple"
    agent: AgentOptions = Field(default_factory=AgentOptions)
    judge: Literal["lexical", "llm"] = Field(
        "lexical",
        description="lexical: deterministic, free, blunt. llm: the configured model judges "
        "faithfulness and relevancy (it also wrote the answers: expect it to be lenient)",
    )
    temperature: float = Field(0.0, ge=0, le=1)
    max_tokens: int = Field(800, ge=64, le=4000)


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    description: str = Field("", max_length=500)
    chunking_strategy: ChunkingStrategy | None = Field(
        None, description="Only for runs that build their own collection"
    )
    chunking: ChunkingConfig | None = Field(
        None, description="Only for runs that build their own collection"
    )
    retrieval: RetrievalOptions = Field(default_factory=lambda: RetrievalOptions(top_k=8))
    answer: AnswerSettings = Field(default_factory=AnswerSettings)
    ks: tuple[int, ...] = DEFAULT_KS

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()

    @field_validator("ks")
    @classmethod
    def _ks(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or any(k < 1 or k > 50 for k in value) or list(value) != sorted(set(value)):
            raise ValueError("ks must be increasing positive numbers up to 50")
        return value

    @property
    def effective_ks(self) -> tuple[int, ...]:
        """The cut-offs that make sense for the number of results requested."""
        top = self.retrieval.top_k
        return tuple(k for k in self.ks if k <= top) or (top,)

    def describe(self) -> dict[str, Any]:
        """The settings as they are recorded with a report."""
        return json.loads(self.model_dump_json(exclude_none=True))


def parse_config(source: str) -> EvalConfig:
    """YAML or JSON text to a configuration. Raises ValueError with a message for people."""
    try:
        data = yaml.safe_load(source)
    except yaml.YAMLError:
        raise ValueError("the configuration is not valid YAML or JSON") from None
    if not isinstance(data, dict):
        raise ValueError("a configuration is a mapping with a name")
    try:
        return EvalConfig.model_validate(data)
    except ValidationError as exc:
        raise ValueError(
            "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        ) from None


def load_config(path: Path) -> EvalConfig:
    try:
        return parse_config(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from None
