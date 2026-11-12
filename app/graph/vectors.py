"""The graph's own vector collection (Phase 5.7): entities, relations and community summaries,
embedded with the collection's embedding model so a question can be matched to graph elements by
meaning. It is separate from the chunk collection so that chunk searches never see graph points."""

from __future__ import annotations

import uuid
from typing import Any

from app.providers.base import Point
from app.providers.registry import Providers

KINDS = ("entity", "relation", "community")


def graph_collection(collection_id: uuid.UUID) -> str:
    return f"atlasg_{collection_id.hex}"


def entity_text(name: str, kind: str, description: str) -> str:
    return f"{name} ({kind.lower()}): {description}" if description else f"{name} ({kind.lower()})"


def relation_text(source: str, predicate: str, target: str, description: str) -> str:
    base = f"{source} {predicate} {target}"
    return f"{base}: {description}" if description else base


async def upsert(
    providers: Providers,
    collection_id: uuid.UUID,
    embed_model: str,
    workspace_id: uuid.UUID,
    items: list[tuple[uuid.UUID, str, str, dict[str, Any]]],  # (id, kind, text, extra payload)
    batch: int = 32,
) -> None:
    if not items:
        return
    embedder = providers.embedder_for(embed_model)
    store = providers.vector_store
    name = graph_collection(collection_id)
    for start in range(0, len(items), batch):
        part = items[start : start + batch]
        vectors = await embedder.embed([text[:2000] for _, _, text, _ in part])
        await store.ensure_collection(name, len(vectors[0]), sparse=False)
        await store.upsert(
            name,
            [
                Point(
                    str(pid),
                    vec,
                    {
                        "kind": kind,
                        "collection_id": str(collection_id),
                        "workspace_id": str(workspace_id),
                        "text": text[:500],
                        **extra,
                    },
                )
                for (pid, kind, text, extra), vec in zip(part, vectors, strict=True)
            ],
        )


async def remove(providers: Providers, collection_id: uuid.UUID, ids: list[uuid.UUID]) -> None:
    if ids:
        await providers.vector_store.delete(
            graph_collection(collection_id), ids=[str(i) for i in ids]
        )
