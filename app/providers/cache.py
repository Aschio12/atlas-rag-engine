"""Remembering query embeddings (Phase 10.4): people ask the same things, and an embedding call
is usually the slowest part of a search that is not the model writing the answer."""

from __future__ import annotations

from collections import OrderedDict

from app.providers.base import Embedder


class EmbeddingCache:
    """A least-recently-used cache keyed by provider, model and text."""

    def __init__(self, max_entries: int):
        self._max = max_entries
        self._items: OrderedDict[tuple[str, str, str], list[float]] = OrderedDict()
        self.hits = self.misses = 0

    async def embed(self, embedder: Embedder, texts: list[str]) -> list[list[float]]:
        if self._max <= 0:
            return await embedder.embed(texts)
        keys = [(embedder.name, embedder.model, text) for text in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self._items))
        fresh = {}
        if missing:
            vectors = await embedder.embed([k[2] for k in missing])  # one batched call
            fresh = dict(zip(missing, vectors, strict=True))
        self.misses += len(missing)
        self.hits += len(keys) - len(missing)
        out = [fresh[k] if k in fresh else self._items[k] for k in keys]
        for key, vector in zip(keys, out, strict=True):
            self._items[key] = vector
            self._items.move_to_end(key)
        while len(self._items) > self._max:
            self._items.popitem(last=False)
        return out
