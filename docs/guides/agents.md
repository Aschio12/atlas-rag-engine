# Agents and the knowledge graph

```
question ─> router ─┬─ chitchat ───────> short reply (no search)
                    ├─ out of scope ───> polite pointer to what the workspace is for
                    ├─ lookup ─────────> the Phase 4 pipeline (one search, one answer)
                    └─ multi-hop / comparison / aggregation ─> agent loop
agent loop: plan ─> retrieve ─> grade ─┬─ enough ──> next step ─> ... ─> answer ─> verify claims ─┐
                                       └─ poor ────> rewrite query / widen scope / web ─┘         └─ one rewrite if a claim is unsupported
```

`POST /answer` and conversation messages take `"strategy": "simple" | "auto" | "agent"` (default `simple`, so nothing changes unless you ask) and an `agent` object with limits. Anything but `simple` leaves a **run** (`GET /v1/workspaces/{id}/runs`, `.../runs/{run_id}`) holding every step the agent took, written as it happened; the streamed answer carries the same steps as `step` events, and the final `done` payload has `agent` (route, plan, budget, whether it was cut short) and `run_id`.

## Router
A question is classified as chitchat, lookup, multi-hop, comparison, aggregation or out of scope. Cheap rules run first (greetings, thanks); then the model; if the model is down, says something unusable or is unsure, keyword rules decide. An off-topic verdict needs high confidence, otherwise the question is searched anyway. Routing is always recorded as the first step.

## Agent loop
Plan (the model's, or the router's sub-questions, or one search), then for each step: retrieve, grade the passages (model in batches, lexical when it cannot), and if the step found nothing useful correct it: a different query, then a wider search across collections, then the web if allowed. Passages another step already collected count for the next one, a rewrite that would repeat a query is skipped, and SQL or document-read steps are not "reworded". Every limit (`max_llm_calls`, `max_tool_calls`, `max_iterations`, `max_tokens`, `timeout_s`) ends the exploring, never the run: the agent answers with what it has and the answer carries a warning. The final answer is only counted against the budget, not blocked by it.

## Verification
After answering, every claim is checked against the sources it cites (model verdicts supported / unsupported / contradicted, lexical when no model). If something fails, the answer is rewritten once with the problems named (`max_regenerations`); what is still unverified is reported in `warnings`, `verification` and a lower confidence, not hidden.

## Tools
`search_collection` (the full retrieval pipeline), `read_document`, `sql_query`, `calculator`, `web_search`. Arguments are validated, results capped. `sql_query` runs over uploaded CSV files loaded into an in-memory SQLite database that is read-only (authorizer allows SELECT only), limited in rows and time. The calculator parses an expression tree (numbers, operators, a few functions, bounded exponents), never `eval`. `web_search` exists only when `WEB_SEARCH_URL` points at a SearXNG JSON endpoint. A workspace can restrict tools with `allowed_tools` in its policy; a request can only narrow that list.

## Knowledge graph
Create a collection with `"graph": {"enabled": true}` and ingestion also extracts entities and relations from every chunk (the model when one is configured, a capitalised-phrase heuristic otherwise; `extractor` chooses). Entities are resolved across documents (case, accents, company suffixes, acronyms, near-identical spellings, never across incompatible types), every entity and relation keeps links to the chunks that state it, and deleting or re-indexing a document removes what only it contributed. Entities are clustered into communities (Louvain, two levels) with a title and summary each, rebuilt a few seconds after the graph changes.
Graph retrieval: **local** (entities the question names and their neighbours), **global** (community summaries), **dual** (specific and general keywords, LightRAG-style). Use it alone at `POST .../collections/{id}/graph/search`, or as a fourth channel next to dense and sparse search: `"graph": {"enabled": true, "mode": "dual"}` in a search or answer request, weighted by `fusion.graph_weight`. Browse it with `GET .../graph`, `/graph/entities`, `/graph/entities/{id}`, `/graph/communities`.

## Teams and deep research
Teams are YAML (`GET /teams/template`): one Researcher (a small tool-picking loop), at most one Critic (says whether the evidence is enough and what to search next, up to `max_rounds`), one Writer (the same grounded, cited, verified generation as any answer). They share a scratchpad and only sources actually retrieved can be cited. `POST /teams/{id}/run` and `POST /research` return `202` with a run id at once; follow progress at `.../runs/{id}/events` (server-sent events: `step`, `progress`, then `done` / `failed` / `cancelled`; works as a replay for finished runs) and stop with `POST .../runs/{id}/cancel`. Research splits a question into sub-questions, searches them in parallel (bounded), numbers every distinct passage once for the whole report, writes each section, a summary, and a validated source list. Runs interrupted by a restart are marked failed on start-up.

## Tests for agents and the graph
Hand-checked unit tests (router rules, grading, claim verification, budget, tool sandboxes including hostile SQL and calculator input, YAML validation, entity resolution, community detection), API tests over documents ingested by the real worker with a scripted model that replies per kind of prompt (routing, corrections, budget exhaustion, regeneration, SQL, tool allowlists, streaming, run ownership, cancellation, research, teams, graph extraction/cleanup/search/fusion). Limitations: no real LLM was run, so plan quality, grading and verification accuracy and the entity-extraction prompt are untested against a real model; the flow engine is an in-house graph runner with LangGraph's shape (LangGraph is not a dependency); communities use Louvain, not Leiden; graph vectors on Qdrant are only exercised in CI-style runs, locally the in-memory store is used; the heuristic extractor is rough by design.
