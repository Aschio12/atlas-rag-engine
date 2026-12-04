"""Version 1 router. Feature routers are mounted here as they are built."""

from fastapi import APIRouter

from app.api import (
    agent_library,
    agents,
    answer,
    api_keys,
    auth,
    automations,
    chunks,
    collections,
    conversations,
    documents,
    eval,
    graph,
    jobs,
    mcp,
    memory,
    policy,
    prompts,
    providers,
    reindex,
    retrievals,
    search,
    sources,
    usage,
    widget,
    workspaces,
)

router = APIRouter(prefix="/v1")
router.include_router(providers.router)
router.include_router(auth.router)
router.include_router(workspaces.router)
router.include_router(collections.router)
router.include_router(documents.router)
router.include_router(jobs.router)
router.include_router(jobs.dead_letter)
router.include_router(chunks.router)
router.include_router(reindex.router)
router.include_router(sources.router)
router.include_router(sources.workspace_router)
router.include_router(search.router)
router.include_router(retrievals.router)
router.include_router(answer.router)
router.include_router(policy.router)
router.include_router(memory.router)
router.include_router(conversations.router)
router.include_router(prompts.router)
router.include_router(agents.router)
router.include_router(agent_library.router)
router.include_router(automations.router)
router.include_router(automations.hooks)
router.include_router(eval.router)
router.include_router(graph.router)
router.include_router(usage.router)
router.include_router(widget.router)
router.include_router(api_keys.router)
router.include_router(mcp.router)
