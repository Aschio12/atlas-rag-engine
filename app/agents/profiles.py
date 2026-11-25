"""Saved agents (Phase 9.1): what an agent is configured to do, and how that becomes the options
of one answer. An agent only narrows what a request could already ask for."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.options import AgentOptions
from app.core.errors import BadRequest, NotFound
from app.db.models import Agent, Collection
from app.generate.options import AnswerOptions
from app.retrieve.options import ContextOptions, GraphOptions, RerankOptions, RetrievalOptions


class AgentRetrieval(BaseModel):
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    top_k: int = Field(8, ge=1, le=20)
    rerank: bool | None = Field(None, description="Default: when the server has a reranker")
    graph: bool = False


class AgentConfig(BaseModel):
    collection_ids: list[uuid.UUID] = Field(
        default_factory=list, max_length=20, description="Empty means every collection"
    )
    tools: list[str] | None = Field(
        None, max_length=10, description="Default: every tool the workspace allows"
    )
    model: str | None = Field(None, max_length=200)
    strategy: Literal["simple", "auto", "agent"] = "auto"
    temperature: float = Field(0.1, ge=0, le=1)
    retrieval: AgentRetrieval = Field(default_factory=AgentRetrieval)
    suggestions: list[str] = Field(
        default_factory=list, max_length=6, description="Starter questions for its test chat"
    )


async def get_agent(session: AsyncSession, workspace_id: uuid.UUID, agent_id: uuid.UUID) -> Agent:
    agent = (
        await session.execute(
            select(Agent).where(Agent.id == agent_id, Agent.workspace_id == workspace_id)
        )
    ).scalar_one_or_none()
    if agent is None:
        raise NotFound("Agent not found")
    return agent


async def existing_collections(
    session: AsyncSession, workspace_id: uuid.UUID, wanted: list[uuid.UUID]
) -> list[uuid.UUID]:
    if not wanted:
        return []
    rows = await session.execute(
        select(Collection.id).where(
            Collection.workspace_id == workspace_id, Collection.id.in_(wanted)
        )
    )
    found = set(rows.scalars())
    return [i for i in wanted if i in found]


async def options_for(
    session: AsyncSession,
    agent: Agent,
    *,
    has_reranker: bool,
    base: AnswerOptions | None = None,
) -> AnswerOptions:
    """The agent's settings laid over a request's. If every collection the agent was limited to
    has been deleted this fails: it must never fall back to reading everything."""
    config = AgentConfig.model_validate(agent.config or {})
    collections = await existing_collections(session, agent.workspace_id, config.collection_ids)
    if config.collection_ids and not collections:
        raise BadRequest("The collections this agent reads from no longer exist; edit the agent")
    search = config.retrieval
    rerank = has_reranker if search.rerank is None else search.rerank
    base = base or AnswerOptions()
    return base.model_copy(
        update={
            "collection_ids": collections or None,
            "persona": agent.persona or None,
            "model": config.model,
            "strategy": config.strategy,
            "temperature": config.temperature,
            "agent": AgentOptions(**{**base.agent.model_dump(), "tools": config.tools}),
            "retrieval": RetrievalOptions(
                mode=search.mode,
                top_k=search.top_k,
                rerank=RerankOptions(enabled=rerank),
                graph=GraphOptions(enabled=search.graph),
                context=ContextOptions(pool=max(12, search.top_k)),
            ),
        }
    )
