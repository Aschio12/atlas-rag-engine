"""Saved agents and the template gallery (Phases 9.1 and 9.2).

* `/agents`: build an assistant (name, persona, collections, tools, model, retrieval) and chat
  with it by sending `agent_id` with a conversation message.
* `/agent-options`: what an agent may be given on this server.
* `/agent-templates`: ready-made agents; cloning one also creates a collection of sample data.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.gallery import BY_KEY, TEMPLATES, AgentTemplate
from app.agents.profiles import AgentConfig, existing_collections, get_agent
from app.api.agents import registry_of
from app.api.answer import policy_of
from app.core import quota
from app.core.auth import MemberAccess, ViewerAccess
from app.core.deps import BlobsDep, SessionDep, SettingsDep
from app.core.errors import BadRequest, Conflict, NotFound
from app.core.limits import limited
from app.db.models import Agent, ChunkingStrategy, Collection
from app.ingest.chunking import ChunkingConfig
from app.ingest.enrichment.config import EnrichmentConfig
from app.ingest.service import create_document

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["agent library"])

MAX_AGENTS = 100


class AgentBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field("", max_length=500)
    persona: str = Field("", max_length=2000)
    config: AgentConfig = Field(default_factory=AgentConfig)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class AgentOut(BaseModel):
    id: uuid.UUID
    name: str
    description: str
    persona: str
    config: AgentConfig
    template: str | None
    created_at: datetime
    updated_at: datetime


class AgentToolOut(BaseModel):
    name: str
    description: str


class AgentOptionsOut(BaseModel):
    models: list[str] = Field(description="The first is the default")
    tools: list[AgentToolOut] = Field(description="Configured here and allowed by the workspace")
    reranker: bool


class AgentTemplateOut(BaseModel):
    key: str
    name: str
    tagline: str
    persona: str
    suggestions: list[str]
    documents: list[str]


class ClonedTemplate(BaseModel):
    agent: AgentOut
    collection_id: uuid.UUID
    documents: int


def _out(agent: Agent) -> AgentOut:
    return AgentOut(
        id=agent.id,
        name=agent.name,
        description=agent.description,
        persona=agent.persona,
        config=AgentConfig.model_validate(agent.config or {}),
        template=agent.template,
        created_at=agent.created_at,
        updated_at=agent.updated_at,
    )


async def _check(
    request: Request, session: AsyncSession, access, settings, config: AgentConfig
) -> None:
    """Refuse a configuration that could not work, when it is saved rather than when it is used."""
    wanted = list(dict.fromkeys(config.collection_ids))
    if len(await existing_collections(session, access.workspace.id, wanted)) != len(wanted):
        raise NotFound("Collection not found")
    if config.model and config.model not in settings.allowed_models:
        raise BadRequest(f"The model {config.model!r} is not allowed on this server")
    known = registry_of(request).known()
    if unknown := [t for t in config.tools or [] if t not in known]:
        raise BadRequest(f"Unknown tool: {unknown[0]}")
    if config.retrieval.rerank and request.app.state.providers.reranker is None:
        raise BadRequest("Reranking was requested but none is configured")


async def _room_for_one_more(session: AsyncSession, workspace_id: uuid.UUID) -> None:
    total = (
        await session.execute(
            select(func.count()).select_from(Agent).where(Agent.workspace_id == workspace_id)
        )
    ).scalar_one()
    if total >= MAX_AGENTS:
        raise Conflict(f"A workspace can hold at most {MAX_AGENTS} agents")


async def _save(session: AsyncSession, agent: Agent) -> AgentOut:
    name = agent.name
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise Conflict(f"An agent named {name!r} already exists") from None
    await session.refresh(agent)
    return _out(agent)


@router.get("/agents", response_model=list[AgentOut])
async def list_agents(access: ViewerAccess, session: SessionDep):
    rows = await session.execute(
        select(Agent).where(Agent.workspace_id == access.workspace.id).order_by(Agent.name)
    )
    return [_out(a) for a in rows.scalars()]


@router.post("/agents", status_code=201, response_model=AgentOut)
async def create_agent(
    body: AgentBody,
    access: MemberAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    await _room_for_one_more(session, access.workspace.id)
    await _check(request, session, access, settings, body.config)
    agent = Agent(
        id=uuid.uuid4(),
        workspace_id=access.workspace.id,
        name=body.name,
        description=body.description,
        persona=body.persona,
        config=body.config.model_dump(mode="json"),
        created_by=access.user.id,
    )
    session.add(agent)
    return await _save(session, agent)


@router.get("/agents/{agent_id}", response_model=AgentOut)
async def read_agent(agent_id: uuid.UUID, access: ViewerAccess, session: SessionDep):
    return _out(await get_agent(session, access.workspace.id, agent_id))


@router.put("/agents/{agent_id}", response_model=AgentOut)
async def update_agent(
    agent_id: uuid.UUID,
    body: AgentBody,
    access: MemberAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
):
    agent = await get_agent(session, access.workspace.id, agent_id)
    await _check(request, session, access, settings, body.config)
    agent.name, agent.description, agent.persona = body.name, body.description, body.persona
    agent.config = body.config.model_dump(mode="json")
    return await _save(session, agent)


@router.delete("/agents/{agent_id}", status_code=204)
async def delete_agent(agent_id: uuid.UUID, access: MemberAccess, session: SessionDep):
    """Automations that used the agent stay, and say it is gone when they next run."""
    await session.delete(await get_agent(session, access.workspace.id, agent_id))
    await session.commit()
    return Response(status_code=204)


@router.get("/agent-options", response_model=AgentOptionsOut)
async def agent_options(access: ViewerAccess, request: Request, settings: SettingsDep):
    registry = registry_of(request)
    names = registry.names(settings, policy_of(access.workspace).allowed_tools)
    specs: dict[str, Any] = {s["name"]: s for s in registry.specs(settings, names)}
    return AgentOptionsOut(
        models=settings.allowed_models,
        tools=[AgentToolOut(name=n, description=specs[n].get("description", "")) for n in names],
        reranker=request.app.state.providers.reranker is not None,
    )


# ---- templates --------------------------------------------------------------------------------


def _template_out(t: AgentTemplate) -> AgentTemplateOut:
    return AgentTemplateOut(
        key=t.key,
        name=t.name,
        tagline=t.tagline,
        persona=t.persona,
        suggestions=list(t.suggestions),
        documents=[name for name, _ in t.documents],
    )


@router.get("/agent-templates", response_model=list[AgentTemplateOut])
async def list_templates(access: ViewerAccess):
    return [_template_out(t) for t in TEMPLATES]


async def _free_name(session: AsyncSession, column, owner, workspace_id, wanted: str) -> str:
    """`wanted`, or `wanted 2`, `wanted 3` ... if the workspace already has it."""
    taken = {
        n.lower()
        for n in (await session.execute(select(column).where(owner == workspace_id))).scalars()
    }
    name, number = wanted, 1
    while name.lower() in taken:
        number += 1
        name = f"{wanted} {number}"
    return name


@router.post(
    "/agent-templates/{key}/clone",
    status_code=201,
    response_model=ClonedTemplate,
    dependencies=[Depends(limited("upload", MemberAccess))],
)
async def clone_template(
    key: str,
    access: MemberAccess,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    blobs: BlobsDep,
):
    """Copy a template into the workspace: a new collection with its sample documents (which are
    processed like any upload) and an agent limited to that collection."""
    template = BY_KEY.get(key)
    if template is None:
        raise NotFound("Template not found")
    workspace_id, user_id = access.workspace.id, access.user.id
    await _room_for_one_more(session, workspace_id)
    size = sum(len(text.encode()) for _, text in template.documents)
    await quota.check_documents(session, settings, workspace_id, size)
    collection = Collection(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        name=await _free_name(
            session,
            Collection.name,
            Collection.workspace_id,
            workspace_id,
            f"{template.name} samples",
        ),
        description=f"Sample documents for the {template.name} template. All of it is made up.",
        chunking_strategy=ChunkingStrategy.RECURSIVE,
        chunking_config=ChunkingConfig().model_dump(),
        enrichment_config=EnrichmentConfig().model_dump(),
        graph_config={},
        embed_model=settings.resolved_embed_model,
    )
    session.add(collection)
    await session.commit()
    await session.refresh(collection)
    collection_id = collection.id
    for filename, text in template.documents:
        await create_document(
            session,
            blobs,
            collection,
            data=text.encode(),
            filename=filename,
            content_type="text/markdown",
            source_type="text",
            extra_meta={"sample": True},
        )
        await session.refresh(collection)
    request.app.state.worker.wake()
    config = AgentConfig(
        collection_ids=[collection_id],
        tools=list(template.tools) if template.tools else None,
        strategy=template.strategy,
        suggestions=list(template.suggestions),
    )
    agent = Agent(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        name=await _free_name(session, Agent.name, Agent.workspace_id, workspace_id, template.name),
        description=template.tagline,
        persona=template.persona,
        config=config.model_dump(mode="json"),
        template=template.key,
        created_by=user_id,
    )
    session.add(agent)
    saved = await _save(session, agent)
    return ClonedTemplate(
        agent=saved, collection_id=collection_id, documents=len(template.documents)
    )
