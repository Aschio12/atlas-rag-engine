# One point per chunk, dense and sparse

## Context

Semantic search misses exact terms such as error codes; keyword search misses paraphrases.

## Decision

Each chunk is one Qdrant point holding a dense embedding and a sparse term vector, fused by rank. The database keeps the text; the index keeps ids and filter fields.

## Consequences

No separate keyword engine. The index can always be rebuilt. Changing the embedding model means re-indexing, because vectors from two models cannot be compared.
