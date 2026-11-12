# Changelog

One line per finished piece of work, newest first. Dates are when the work was committed.

## Phase 6: evaluation and observability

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
