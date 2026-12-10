# Walk through the API

Every feature from a browser, using Swagger UI (a test page for the API, not the product UI).

```bash
export DATABASE_URL=sqlite+aiosqlite:///./atlas-dev.db
alembic upgrade head      # creates the local SQLite database
LLM_PROVIDER=fake EMBED_PROVIDER=fake VECTOR_STORE=memory LOG_FORMAT=console \
  uvicorn app.main:app --reload
```

Open <http://localhost:8000/docs> and:

1. **Register**: `POST /v1/auth/register` with the pre-filled example.
2. **Login**: `POST /v1/auth/login` with the same email and password. Copy the `access_token`.
3. **Authorize**: click the green **Authorize** button at the top, paste the token, confirm. Protected endpoints now work.
4. **Workspace**: `POST /v1/workspaces` with `{"name": "Acme Support"}`. Copy its `id`.
5. **Collection**: `POST /v1/workspaces/{workspace_id}/collections` with the workspace id and `{"name": "Product manuals"}`; then `GET` the same path to list it.
6. **Providers**: `POST /v1/providers/playground/chat` and `/similarity` check the model wiring (fake providers echo and rank by shared words).

Errors come back as `application/problem+json` and every response carries an `X-Request-ID` header that also appears in the server log. Try a wrong password (401), a duplicate email (409) or a blank name (422).

## Upload and watch a document being processed

7. **Upload**: `POST /v1/workspaces/{workspace_id}/collections/{collection_id}/documents`, choose any PDF, DOCX, PPTX, HTML, Markdown, CSV or text file (or use `.../documents/text` to paste text, or `.../documents/url` to fetch a page). The response already contains a `job`.
8. **Watch the job**: `GET /v1/workspaces/{workspace_id}/jobs/{job_id}` shows `queued` then `done` (or `failed` with a readable reason). `GET .../jobs/{job_id}/events` streams the same changes live (server-sent events).
9. **Read what was extracted**: `GET .../documents/{document_id}/parsed` returns the clean text, the page map and the headings. Every future citation will point into this text.
10. **Choose how documents are split**: when creating a collection set `chunking_strategy` (`fixed`, `recursive`, `semantic`, `parent_child`, `contextual`) and optionally `chunking_config`. Try `POST /v1/workspaces/{workspace_id}/chunking/preview` first: paste text, pick a strategy and sizes and see the chunks and statistics without storing anything. After a document is ready, `GET .../documents/{document_id}/chunks` lists its stored chunks with offsets, page and heading breadcrumb.
11. **Enrich and index**: every ready document has `metadata.indexing` (points written, vector size, model). `GET .../collections/{collection_id}/index` compares the vector store's point count with what the documents wrote (`in_sync`). Create a collection with `"enrichment": {"summaries": true, "questions": true}` to add LLM summaries and hypothetical questions to each chunk (they show up in `.../chunks`).
12. **Connect a source**: `POST .../collections/{collection_id}/sources` with `{"type": "web", "config": {"url": "https://example.com/docs/"}}` (reads the sitemap) or `{"type": "github", "config": {"repo": "owner/name"}}`. It returns 202 right away; poll `GET .../sources/{source_id}` for `status` and counters (`created`, `updated`, `unchanged`, `removed`, `failed`). `POST .../sync` runs it again: only changed items are re-ingested and vanished ones are removed.
13. **Change your mind**: `POST .../collections/{collection_id}/reindex` with a new `chunking_strategy` / `chunking_config` / `enrichment` / `embed_model` rebuilds every document from its stored text (admin only; refused while documents are still processing). `POST .../documents/{document_id}/reindex` rebuilds one.
14. **Search**: `POST /v1/workspaces/{workspace_id}/search` with `{"query": "how long do refunds take?"}` returns the best passages (hybrid by default) with their page, heading path, character offsets, scores per stage and the reasons they were chosen, plus a `trace` of every stage. Try `"mode": "dense"` or `"sparse"`, `"top_k": 5`, and `"filters": [{"field": "language", "op": "eq", "value": "en"}]`.
15. **Tag documents and filter on the tags**: upload with `attributes` (`{"year": 2024, "author": "Chen"}`) or `PATCH .../documents/{id}`, then search with `{"field": "attr.year", "op": "gte", "value": 2023}`. `GET .../search/fields` lists every field and the values that exist. With `"self_query": {"enabled": true}` the question "papers after 2023 about retrieval" can set that filter itself.
16. **Inspect a search**: every search returns a `retrieval_id`; `GET /v1/workspaces/{workspace_id}/retrievals/{id}` shows the whole trace later.
17. **Ask a question**: `POST /v1/workspaces/{workspace_id}/answer` with `{"question": "How long do refunds take?"}` returns an answer with `[S1]` citations that map to a document, page and character span, a confidence badge with its reasons, and the sources it was based on. Ask something the documents do not cover and it says so (`abstained: true`) instead of guessing. With no model configured, the fake LLM answers extractively (it copies the best-matching sentences), which is enough to see everything work.
18. **Watch it stream**: add `"stream": true` to get server-sent events: `retrieval` (the sources, before any text), `token`, `citation`, then `done` with the final checked answer.
19. **Hold a conversation**: `POST .../conversations`, then `POST .../conversations/{id}/messages` with `{"content": "..."}`. Follow-up questions are rewritten using the earlier turns, long conversations are summarised, and `GET .../conversations/{id}` shows the saved turns with their citations.
20. **Shape the assistant**: `PUT .../policy` sets house rules, blocked terms, a disclaimer and PII/injection defaults; `POST .../memory` adds a fact the assistant is told in every conversation (`GET /v1/prompts` shows the prompts it runs on).
21. **Try the guards**: upload the same file again (409 with the existing document id), rename an `.exe` to `.pdf` (415), upload something over the size limit (413), submit `http://169.254.169.254/` as a URL (400, blocked).

The fake providers are deterministic stand-ins for wiring checks. For real models set `LLM_PROVIDER=ollama` (default) with Ollama running, or `openai` / `anthropic` with an API key; see [configuration](configuration.md). Playground endpoints return 404 when `APP_ENV=prod`.
