# Evaluation and observability

```
golden set (questions + evidence + unanswerable) ──> atlas eval run ──> retrieval metrics + answer metrics ──> JSON + Markdown report
                                                  └─> atlas eval ablate (chunker x retriever x reranker x agent) ──> the README table
committed baseline ──> atlas eval gate (CI) ──> fail if recall, faithfulness, ... drop
every answer ──> tokens, cost, ms per stage;  every request ──> OpenTelemetry spans (optional)
```

## Golden sets
`benchmarks/suites/kestrel-docs/` holds a suite: 12 short pages of a fictional cloud product and 73 questions about them: 18 keyword lookups, 25 paraphrases, 16 that need two facts, 6 unrelated to the product and 8 **near-miss** questions (about the product, but the pages do not say: "Is there a Singapore region?"). Each answerable question names where the answer is (a document and a phrase a retrieved passage must contain, so the numbers survive a change of chunking) and has a reference answer; 24 are marked `smoke` for CI. `atlas eval validate` checks every evidence phrase against the corpus. Golden sets can also live in a workspace (`/eval/sets`, JSONL import and export). `atlas eval generate` drafts questions with a model: it quotes the sentence each answer rests on, a quote that is not word for word in the passage discards the draft, and everything it writes starts `reviewed: false` (runs can skip unreviewed questions). **Who wrote these 73 questions:** the assistant that helped build this repo, not a domain expert; the evidence phrases are machine-checked, the questions and reference answers have not been reviewed by a second person.

## Metrics
Retrieval: recall@k, precision@k, hit@k, MRR, nDCG@k. Answers (RAGAS-style definitions, our own code, so no LangChain and no numbers comparable with published RAGAS scores): **faithfulness** (share of the answer's claims the context supports), **answer relevancy**, **context precision** and **context recall** (does the passage that holds the evidence reach the model, and high), **citation precision and recall** (do the cited sources carry the evidence), **answer correctness** (token F1 against the reference), and **abstention** (declines unanswerable questions, does not decline answerable ones). Faithfulness and relevancy are judged by a deterministic lexical judge by default (free, blunt) or by the configured LLM (`judge: llm`; if it fails on an answer the lexical judge steps in and the report counts it).

## Running it
```
atlas eval run    --suite benchmarks/suites/kestrel-docs --config benchmarks/configs/hybrid-rerank.yaml --out report.md --json report.json
atlas eval ablate --suite benchmarks/suites/kestrel-docs --matrix benchmarks/matrices/readme.yaml --out ablation.md
atlas eval run    --workspace <id> --set <name> --config ...      # against your own collections; stored in eval_runs
```
Or `POST /v1/workspaces/{id}/eval/runs` (background; poll `/eval/runs/{id}`, `/report.md`, `/eval/compare`). By default it runs in a throwaway in-memory workspace with the deterministic fake providers (about 10 seconds and 130 MB for the full suite; the 36-cell ablation takes under 3 minutes and 170 MB); `--use-env` uses the configured providers. A configuration chooses chunking, retrieval, reranking and answering (`strategy: simple | auto | agent`); chunking can only vary in runs that build their own collection.

**Measured results** (fake providers, 73 questions; `benchmarks/results/` has the full reports and the 36-cell table). Default pipeline (recursive chunks, hybrid search, reranked, one-shot answer): recall@1 0.610, recall@5 0.932, MRR 0.795; keyword questions MRR 0.96, paraphrases 0.69, two-fact questions 0.78. All 59 answerable questions were answered; 6 of 6 unrelated questions were declined but **0 of 8 near-miss questions were**. Averaged over the matrix, the retriever mattered most (recall@5: sparse 0.92, hybrid 0.88, dense 0.76), then chunking (fixed 0.81 vs recursive and parent-child 0.88) and reranking (0.81 off, 0.90 on: it lifted dense search from 0.61 to 0.93 and hybrid from 0.90 to 0.93, and slightly lowered sparse, 0.97 to 0.93); the agent did not change retrieval and raised abstention on unanswerable questions (0.43 to 0.52) at the price of declining 8.5% of answerable ones. **What this does not show:** the fake embedder is a hashed bag of words and the fake LLM copies the best-matching sentences, so these numbers measure the wiring and the effect of choices on a lexical setup. Faithfulness is 1.000 everywhere because the fake model cannot say anything the sources do not; it only becomes informative with a real model. Nothing here predicts how real embedding models or LLMs score.

## The CI gate
The `eval-gate` job runs the 24 smoke questions and compares seven headline metrics with `benchmarks/baselines/smoke.json`; a drop beyond the tolerance (0.06 for most: a bit more than one question) fails the build, a rise in false abstentions too, and a changed suite without a refreshed baseline too. With the fake providers eight repeated runs gave identical numbers, so the tolerance guards against a change in behaviour, not noise. Refresh with `atlas eval baseline` after an intended change. It uses a fake model to stay free, so it catches retrieval and pipeline regressions, not changes in real model quality.

## Cost and latency
Every answer's `usage` has prompt and completion tokens, `latency_ms` (retrieval, generation, first token, total), `stages_ms` (time per retrieval stage) and `cost`. Atlas ships **no prices**: set `MODEL_PRICES` (per million tokens, by model, `provider:model` or `provider:*`) and `cost` is computed, otherwise it says `known: false` instead of guessing. Agent answers are costed over every model call of the run. Reports show latency percentiles, tokens and cost per question.

## Tracing
With `OTEL_EXPORTER_OTLP_ENDPOINT` set (and `pip install .[otel]`) there is a span for each request, answer, retrieval stage, generation, agent step and ingestion stage; without it tracing is off and nothing is imported. Spans carry durations, counts, model names and outcomes, never question, answer or passage text. `docker compose --profile observability up` starts Phoenix; Langfuse accepts the same OTLP export. The exporter and the Phoenix container were **not run here** (the machine's memory is small and Docker Hub is unreliable); the span structure is tested with an in-memory exporter and `docker compose config` validates the file.

## Feedback loop
`GET /eval/feedback` lists your own thumbs-down answers with their question and cited documents (private: nobody else's); `POST /eval/sets/{id}/promote` turns one into a golden question once you say where the right answer is (or that the documents cannot answer it). It starts unreviewed; `PATCH .../items/{id}` with `reviewed: true` signs it off.
