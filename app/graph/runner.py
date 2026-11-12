"""Rebuilding a collection's communities in the background (Phase 5.7).

Extracting a document's entities is part of ingesting it, but communities are a property of the
whole graph and every new document can change them. Each graph change calls `schedule`; after a
quiet moment (`debounce_s`, so a burst of documents causes one rebuild, not one per document) the
communities are recomputed. `rebuild` does it now, for the API and for tests. A rebuild never runs
twice at once for a collection, and a failure is recorded in the collection's graph state instead of
disappearing into a log.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models import Collection
from app.graph.communities import rebuild_communities
from app.graph.config import GraphConfig
from app.graph.stage import uses_llm
from app.providers.registry import Providers

log = logging.getLogger("atlas.graph")


class GraphRunner:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        providers: Providers,
        settings: Settings,
        debounce_s: float = 3.0,
    ):
        self._sessionmaker = sessionmaker
        self._providers = providers
        self._settings = settings
        self._debounce = debounce_s
        self._pending: dict[uuid.UUID, asyncio.Task] = {}
        self._locks: dict[uuid.UUID, asyncio.Lock] = {}

    def schedule(self, collection_id: uuid.UUID) -> None:
        """Rebuild after things have been quiet for the debounce period."""
        if (task := self._pending.get(collection_id)) is not None and not task.done():
            task.cancel()
        self._pending[collection_id] = asyncio.create_task(self._later(collection_id))

    async def _later(self, collection_id: uuid.UUID) -> None:
        await asyncio.sleep(self._debounce)
        try:
            await self.rebuild(collection_id)
        except Exception:
            log.exception("community rebuild failed", extra={"collection_id": str(collection_id)})

    async def rebuild(self, collection_id: uuid.UUID) -> dict:
        lock = self._locks.setdefault(collection_id, asyncio.Lock())
        async with lock, self._sessionmaker() as session:
            collection = await session.get(Collection, collection_id)
            if collection is None:
                return {}
            cfg = GraphConfig.model_validate(collection.graph_config or {})
            if not cfg.enabled:
                return {}
            collection.graph_state = {**(collection.graph_state or {}), "status": "building"}
            await session.commit()
            try:
                llm = (
                    self._providers.llm
                    if cfg.communities and uses_llm(cfg, self._providers)
                    else None
                )
                counts = await rebuild_communities(session, self._providers, collection, llm)
                await session.commit()
            except Exception as exc:
                await session.rollback()
                collection = await session.get(Collection, collection_id)
                if collection is not None:
                    collection.graph_state = {
                        **(collection.graph_state or {}),
                        "status": "failed",
                        "error": type(exc).__name__,
                    }
                    await session.commit()
                raise
            return counts

    async def wait(self) -> None:
        """Wait for scheduled rebuilds (tests, shutdown)."""
        while pending := [t for t in self._pending.values() if not t.done()]:
            await asyncio.gather(*pending, return_exceptions=True)

    async def shutdown(self) -> None:
        for task in self._pending.values():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
