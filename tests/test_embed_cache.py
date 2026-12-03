"""The query embedding cache (Phase 10.4)."""

from app.providers.cache import EmbeddingCache
from app.providers.fake import FakeEmbedder


class Counting(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.batches = []

    async def embed(self, texts):
        self.batches.append(list(texts))
        return await super().embed(texts)


async def test_repeats_are_not_embedded_again_and_old_ones_are_dropped():
    cache, embedder = EmbeddingCache(2), Counting()
    first = await cache.embed(embedder, ["a", "b", "a"])
    assert first[0] == first[2] and embedder.batches == [["a", "b"]]
    assert await cache.embed(embedder, ["a"]) == [first[0]]
    await cache.embed(embedder, ["c"])  # pushes "b" out, the least recently used
    await cache.embed(embedder, ["b"])
    assert embedder.batches == [["a", "b"], ["c"], ["b"]]
    assert cache.hits == 2


async def test_zero_entries_turns_it_off():
    cache, embedder = EmbeddingCache(0), Counting()
    await cache.embed(embedder, ["a"])
    await cache.embed(embedder, ["a"])
    assert len(embedder.batches) == 2
