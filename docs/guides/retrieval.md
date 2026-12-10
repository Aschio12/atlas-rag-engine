# Search and retrieval

```
question ─> [rewrite] ─> [self-query filters] ─> [multi-query / step-back / sub-questions / HyDE]
        ─> dense search ┐
        ─> sparse search ├─> resolve against the database ─> fuse (RRF or weighted)
        (one pair per    ┘        ─> [rerank top 50] ─> top_k hits ─> [assemble context]
         query variant)                        every stage writes to the trace
```

Everything in brackets is a switch. One request:

```json
POST /v1/workspaces/{id}/search
{
  "query": "recipes after 2023 about spaghetti",
  "mode": "hybrid", "top_k": 8, "pool": 50,
  "filters": [{"field": "language", "op": "eq", "value": "en"}],
  "fusion": {"method": "rrf", "k": 60},
  "rerank": {"enabled": true, "candidates": 50},
  "transforms": {"multi_query": true, "hyde": false},
  "self_query": {"enabled": true},
  "context": {"enabled": true, "max_tokens": 3000, "neighbors": 1},
  "history": [{"role": "user", "content": "Show me pasta dishes"}]
}
```

Every option has a default that works, so `{"query": "..."}` alone is a hybrid search.

## Dense and sparse search

The query is embedded once per embedding model in play (each collection fixes its own), and each collection is searched in its vector store: **dense** by cosine similarity, **sparse** by BM25-style term overlap (accent-folded, lightly stemmed, IDF from Qdrant). Sparse hits say which query terms matched.

* **Always scoped.** Workspace and collection filters are added by the server after yours, and the filter language cannot name them. A `collection_ids` entry from another workspace gets the same 404 as one that does not exist. Viewers can search.
* **What is served is current.** Passage text comes from the database. A point is used only if its chunk exists in the collection it claims and its `index_version` is the one the document's record says is current, so leftovers of an interrupted or older indexing run never show up, nor hide valid results. Points are then collapsed per chunk: a chunk reached through one of its generated questions is returned once, with `matched: "question"`.
* **Limits.** `pool` (10 to 100, default 50) candidates are taken per channel, from at most 2x as many points; a search that has to discard most of them can return fewer than `top_k` hits even though more exist. `min_score` is a cosine threshold and only valid in `dense` mode. Scores of different embedding models, and BM25 scores of different collections, are not comparable; the trace says so and fusion uses ranks.

## Metadata filters

A list of conditions that must all hold, on `document_id`, `source_id`, `source_type`, `file_type`, `language`, `title`, `heading`, `page`, `created_at`, and on document attributes as `attr.<name>`. Operators: `eq`, `ne`, `in`, `nin`, and `gt`, `gte`, `lt`, `lte` for numbers and dates. Codes are lowercased, ids validated, dates parsed (ISO 8601, UTC without a zone; a bare date means the whole day, so `lte 2023-12-31` includes the 31st). Redundant or contradictory combinations are a 422 with a readable message. Filters run inside the vector store, so top-k is taken after filtering.

**Attributes** are a flat map you attach to a document: text, numbers, booleans or lists of tags (`{"year": 2024, "author": "Chen", "tags": ["rag"]}`), given on upload, text and URL ingestion or edited with `PATCH`, which updates the vector index in place without re-embedding. Store dates as numbers (a year, or Unix seconds) so they can be compared. Documents indexed before attributes and the document fields (source type, file type, creation time) existed lack them in the index until re-indexed (`POST .../reindex`); filters on them skip such documents.

## Fusion

Hybrid mode fuses the dense and sparse rankings (and the rankings of every query variant). **Reciprocal Rank Fusion** (default) scores `weight / (k + rank)` per list, needs no score calibration and is hard to skew with one outlier; **weighted** fusion min-max normalises each list and sums with weights. `dense_weight`, `sparse_weight`, `variant_weight` and `k` are tunable. Both are pure functions with known-ranking tests, and ties break deterministically.

## Reranking

`rerank.enabled` re-scores the best `rerank.candidates` (default 50; never fewer than `top_k`) with a cross-encoder, which reads the question and passage together and is far more accurate than comparing embeddings. Configure `RERANK_PROVIDER`: `cohere` (the Cohere `/rerank` API, also Jina or any server copying it via `RERANK_BASE_URL`), `llm` (the configured chat model grades passages), `local` (a sentence-transformers cross-encoder, default `BAAI/bge-reranker-base`, needs `pip install .[rerank]`), `fake`, or `none` (default: asking for reranking is then a 400). Scores are cached by (reranker, normalised query, chunk id, passage hash) in a TTL'd LRU, so a repeated or overlapping search only pays for unseen pairs and an edited passage never reuses an old score. If the reranker is down, the search still answers in fused order with a warning.

## Query transforms

Each is its own switch because each costs an LLM call: `rewrite` (make a follow-up standalone using `history`), `multi_query` (a few differently worded queries), `hyde` (embed a hypothetical answer; dense only), `step_back` (also search a broader question), `decompose` (search each sub-question). Their rankings are fused with the main query's. The model's output is only ever used as search text (it cannot change filters or scopes), replies are validated strictly, and a failed transform is skipped with a warning.

## Natural-language filters

`self_query.enabled` shows the model a catalogue of what really exists in the workspace (built-in fields with their values; every attribute with its type, range and values) plus today's date, and asks for a cleaned query and filters. Nothing is trusted: each condition passes the same validation as yours, invented attributes and values a complete catalogue says do not exist are dropped, conflicts with your explicit filters are resolved in your favour, at most five are kept, and every rejection is reported with its reason. If the inferred filters match nothing, the search is repeated without them (`fallback`, on by default) with a warning.

## Context assembly

`context.enabled` turns the best `context.pool` passages into labelled blocks (`S1`, `S2`, ...) within `max_tokens`: near-duplicates are dropped, maximal marginal relevance prefers passages that add something new (`mmr_lambda`), a child chunk becomes its parent section (parent-child collections) or gains `neighbors` chunks either side, and pieces that overlap or sit a blank gap apart are merged into one block that is the exact slice of the stored document text. Blocks are packed greedily into the budget (an expansion that does not fit falls back to the matched chunk), then ordered `edges` (best first and last, the weakest in the middle, where models attend least), `relevance` or `document`. Each block lists the chunks it contains and which of them retrieval returned.

## Trace and history

The response's `trace` is a versioned (`schema_version`), self-contained object: the options used, every stage with timings and counts, the best 20 candidates with scores after each ranking stage, reranker movements, dropped and rejected items, and a card (title, page, headings, preview) for every passage mentioned. Each search is saved (`record`, on by default) without passage text; `GET .../retrievals` lists your searches (admins see everyone's), `GET .../retrievals/{id}` returns one with its full trace, and the newest `RETRIEVAL_HISTORY_LIMIT` (500; 0 turns saving off) per workspace are kept. The Retrieval Inspector in Studio shows it, and chat messages keep it.

## Benchmark

`python -m app.retrieve.bench` indexes a committed corpus (`benchmarks/phase3/corpus`, twelve documents) through the real ingestion pipeline and searches 36 golden questions (keyword, paraphrase, multi-passage; each with the document and phrase that answers it) with dense, sparse, hybrid and hybrid+rerank, reporting recall@k, hit@k, MRR and nDCG. Relevance is judged by evidence phrase, so results stay comparable when you change chunking. `--use-env` benchmarks the providers configured in the environment instead of the fakes.

The committed baseline (`benchmarks/phase3/report.md`) was produced with the **fake providers**, whose embedder is a hashed bag of words and whose reranker is word overlap. It checks the wiring and guards against regressions (a test fails if the numbers move by more than about one question), but says nothing about real embedding models: on it BM25 beats vector search, which would not hold with a real model. Numbers for real models are produced by running the command with `EMBED_PROVIDER` and `RERANK_PROVIDER` set; that comparison was not run here.

## Tests for retrieval

Unit tests with hand-computed expectations (fusion, metrics, MMR, exact merging, filter normalisation), API tests over documents ingested by the real worker (isolation between workspaces, stale and orphaned points, every option and its validation, failure degradation), a regression gate on the benchmark, and Qdrant live tests in CI. Limitations: the Qdrant adapter's newer calls (filters, nested keys, `set_payload`, vector reads) are verified against a real server only in CI; the Cohere-compatible and local cross-encoder rerankers are tested against mocks and an injected model, not against a live service; self-query, rewrite and the other transforms are tested with scripted model replies, not with a real LLM.
