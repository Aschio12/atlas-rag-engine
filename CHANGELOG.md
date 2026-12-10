# Changelog

One line per finished piece of work, newest first. Dates are when the work was committed.

## Unreleased

### Phase 12: showcase

- 12.1 README with a tour of the app, what is different, a diagram of the question flow and measured results.
- 12.2 Three 90-second demo scripts: a two-part question, the retrieval inspector, a question it cannot answer.
- 12.3 Script and shot list for a two and a half minute video (the video itself is not recorded yet).
- 12.4 "What I measured": stand-in and real-model results side by side, and what they do not show.
- 12.5 Benchmark workflow with real models (nomic-embed-text, bge-reranker-base, qwen2.5:3b); repository topics.

## 0.11.0 - 2026-12-10

The first release: everything from Phases 1 to 11. Ingestion, hybrid and graph retrieval, cited
answers, an agent, evaluation with a CI gate, workspaces with limits, a chat widget, an MCP server,
and now one-command setup, a production stack and a documentation site. Tested with deterministic
stand-in models; answer quality with real models has not been measured.

### Phase 11: packaging and deployment

- 11.1 `docker compose up` runs the whole demo with Ollama and loads a sample corpus and golden set (`atlas demo seed`); a second file runs it with no models.
- 11.2 `docker-compose.prod.yml`: HTTPS through Caddy, nothing else exposed, backup script.
- 11.3 `REGISTRATION_OPEN` and `WORKSPACE_CREATION_OPEN` switches and a read-only visitor account for a public demo, with a guide.
- 11.4 Documentation site: architecture, how-to guides, generated API reference, decision records.
- 11.5 Release workflow: container images on GHCR and a GitHub Release from this file.
- Fixed: the Docker image never included the migrations, so the compose stack started with an empty database; two workers creating a vector collection at once could fail a job; the unused Redis service is gone.

## Phase 10: platform hardening

- 10.7 MCP server at `/v1/mcp` (search_documents, list_collections) with workspace API keys, and `atlas mcp` for stdio clients.
- 10.6 Embeddable chat widget: per-site key, origin allow-list enforced by `frame-ancestors`, agents limited to chosen projects.
- 10.5 Fallback model after one retry, idempotency keys on webhooks, and a dead-letter queue for failed ingestion jobs.
- 10.4 Query embedding cache, parallel embedding across models, a load test with p50 and p95 budgets.
- 10.3 Webhook addresses encrypted, security headers and body ceiling, strict CORS origins, URL fetches pinned to the checked address, parsed-text cap, dependency audit in CI, SECURITY.md.
- 10.2 Per-workspace rate limits and quotas, login attempt limit, usage endpoint.
- 10.1 Tenancy tests that walk every workspace route and attack retrieval across workspaces.

## Phase 9: agents, teams and automations (engine side)

- 9.6 Every connector sync keeps a log of what happened to each item (failures first to stay), and `GET /workspaces/{ws}/sources` lists a workspace's connectors with their collection.
- 9.4 Automations: schedule (five-field cron with a time zone), new document and webhook triggers; run an agent, send its answer to Slack, a webhook or email, or refresh a connector. The runs table is the queue.
- 9.2 Five agent templates (support, research, docs, contracts, hotel concierge); cloning one makes an agent and a collection of made-up sample documents.
- 9.1 Saved agents (name, persona, collections, tools, model, retrieval settings); chat with one by sending `agent_id`. `AGENT_MODELS` is the allow-list of extra models.


- 6.9 Thumbs-down answers can be promoted into a golden set (`/eval/feedback`, `/eval/sets/{id}/promote`); they start unreviewed.
- 6.8 Every answer reports tokens, time per retrieval stage and cost; cost comes from `MODEL_PRICES` and is unknown, never guessed, without a price.
- 6.7 OpenTelemetry spans for the request, the answer, each retrieval stage, generation, agent steps and ingestion stages; off unless an OTLP endpoint is set; Phoenix in Compose under a profile.
- 6.6 CI job `eval-gate` runs the smoke questions and fails on a drop beyond the tolerances in `benchmarks/baselines/smoke.json`.
- 6.5 `atlas eval ablate` runs a matrix (chunker x retriever x reranker x agent) and prints the README table plus what each choice is worth on average.
- 6.4 `atlas eval run` writes JSON and Markdown reports; runs against a workspace are stored in `eval_runs` and available at `/eval/runs`.
- 6.3 Generation metrics: faithfulness, answer relevancy, context precision and recall, citation precision and recall, answer correctness, abstention behaviour (RAGAS-style, own code).
- 6.2 Retrieval metrics gain precision@k next to recall, hit, MRR and nDCG.
- 6.1 Golden sets: a 73-question suite over the Kestrel corpus (keyword, paraphrase, multi-hop, near-miss and unanswerable), a question generator that checks its own quotes, golden sets per workspace.

## Phase 5: agentic and graph RAG

- Router, corrective agent loop, claim verification, sandboxed tools, run records with live events, deep research, YAML teams.
- Knowledge graph with entity resolution, communities and local/global/dual retrieval fused into search.

## Phase 4: grounded generation

- Versioned prompts, validated citations, streaming, conversation memory, abstention with a confidence score, workspace rules and guardrails.

## Phase 3: hybrid retrieval

- Dense, sparse and hybrid search, fusion, reranking, query transforms, filters, context assembly, saved traces and a retrieval benchmark.

## Phase 2: ingestion

- Upload, queue and worker, parsers, chunking strategies, enrichment, indexing, connectors, re-indexing.

## Phase 1: foundation

- Configuration, database and migrations, providers, auth, error handling, logging, workspaces and collections.
