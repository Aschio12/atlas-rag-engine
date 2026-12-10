# Hardening, widget and MCP

**Isolation.** Every workspace route checks membership and answers 404 to anyone else; searches are filtered by workspace on the server after any filter the caller sends. `tests/test_tenancy.py` walks every route in the API description, so a new route is covered the day it is added.

**Limits and usage.** Questions, searches and uploads are rate limited per workspace (`RATE_LIMIT_PER_MINUTE`, with `Retry-After`) and counted per day; `QUOTA_DOCUMENTS`, `QUOTA_STORAGE_MB` and `QUOTA_QUESTIONS_PER_DAY` cap what a workspace may hold and ask. `GET /v1/workspaces/{ws}/usage` shows both. Rate limits are kept in memory, so they count per API process.

**Security.** See [Security](../security.md). **Performance:** query embeddings are cached and models embed side by side; `python loadtest/run.py` checks p50 and p95 against `loadtest/budgets.json` ([last results](https://github.com/Aschio12/atlas-rag-engine/blob/main/loadtest/results.md), measured with fake models).

**Resilience.** Ingestion jobs are idempotent and retried with backoff; those that run out of attempts are listed at `/v1/workspaces/{ws}/dead-letter` to retry or discard. `LLM_FALLBACK_PROVIDER` names a second model, used after one retry when the first is down (never halfway through a streamed answer, and its tokens are priced as the first model's). A webhook call with an `Idempotency-Key` header starts one run however often it is repeated.

## Embeddable chat widget

An admin registers a website with an agent and the origins allowed to embed it (`/v1/workspaces/{ws}/widget-sites`), then the site adds:

```html
<script src="https://your-atlas.example/widget.js" data-key="pk_..."></script>
```

The chat runs in an iframe served by the engine with `frame-ancestors` set to those origins. The agent must be limited to chosen projects; visitors get a plain search-and-answer with no tools and no workspace memory, within their own rate limit and the workspace's quota. The site key is public by nature: the origin list stops other websites framing the chat, not a script outside a browser.

## MCP server

Create a key (`POST /v1/workspaces/{ws}/api-keys`) and point an MCP client at the workspace. It gets two read-only tools, `search_documents` and `list_collections`.

```bash
# over HTTP
claude mcp add --transport http atlas http://localhost:8000/v1/mcp --header "Authorization: Bearer atlas_sk_..."
# or over stdio
ATLAS_API_KEY=atlas_sk_... atlas mcp --url http://localhost:8000
```
