"""What a caller can ask of the agent (Phase 5)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AgentOptions(BaseModel):
    """Limits and switches for an agent run. Every limit ends a run gracefully: the agent stops
    exploring and answers with what it has, and the answer says it was cut short."""

    max_steps: int = Field(4, ge=1, le=6, description="Most things the plan may look up")
    max_iterations: int = Field(6, ge=1, le=12, description="Most search-grade-rewrite cycles")
    max_llm_calls: int = Field(14, ge=2, le=40, description="Model calls besides the final answer")
    max_tool_calls: int = Field(10, ge=1, le=30)
    max_tokens: int = Field(40_000, ge=2_000, le=400_000, description="Prompt plus completion")
    timeout_s: float = Field(90.0, ge=5, le=600)
    corrective: bool = Field(
        True, description="Rewrite, widen or change source when results are poor"
    )
    max_corrections: int = Field(2, ge=0, le=3, description="Corrective attempts per plan step")
    min_relevant: int = Field(1, ge=1, le=5, description="Relevant passages a step needs")
    verify: bool = Field(True, description="Check every claim against its sources after answering")
    max_regenerations: int = Field(
        1, ge=0, le=2, description="Rewrites of an answer that failed it"
    )
    tools: list[str] | None = Field(
        None,
        description="Tools the agent may use; default: every configured tool the workspace allows",
    )
    top_k: int = Field(5, ge=1, le=10, description="Passages taken per search")
