# Atlas RAG Engine

Backend of **Atlas**, a multi-workspace RAG platform: hybrid retrieval (BM25 + dense + RRF), 
reranking, a knowledge graph, an agent for multi-step questions, citation-grounded answers and a
built-in evaluation harness. The web app is
[atlas-rag-studio](https://github.com/Aschio12/atlas-rag-studio).

**[Documentation](https://aschio12.github.io/atlas-rag-engine/)** ·
[Releases](https://github.com/Aschio12/atlas-rag-engine/releases) ·
[Changelog](CHANGELOG.md) · [Security](SECURITY.md)

[![CI](https://github.com/Aschio12/atlas-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Aschio12/atlas-rag-engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Aschio12/atlas-rag-engine)](https://github.com/Aschio12/atlas-rag-engine/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

![Asking a question in Atlas Studio: a cited answer, the retrieval inspector and the knowledge graph](docs/images/atlas-tour.gif)

<sub>Recorded with the stand-in models (`docker-compose.fake.yml`), so the answer is copied from
the best passage. The pipeline, citations and inspector are the real ones.</sub>

## Why it is different

- **Every answer shows its work.** Each `[S1]` points to a document, page and character span; the
  [inspector](docs/images/inspector.png) shows what dense search, keyword search, fusion and the
  reranker each did (`app/retrieve/pipeline.py`, `app/generate/citations.py`).
- **It says "I couldn't find this".** A confidence score stops the model from being called when
  the evidence is thin, and the model can decline too (`app/generate/confidence.py`).
- **Hybrid search, a knowledge graph and an agent** for questions that need two facts
  (`app/retrieve/fusion.py`, `app/graph/`, `app/agents/agent.py`).
- **Measured, with a gate.** 73 golden questions, RAGAS-style metrics, an ablation over 36
  configurations, and a CI job that fails a change that makes retrieval worse (`app/eval/`).
- **Built to run for others.** Workspaces and roles, rate limits and quotas, a chat widget for any
  website, an MCP server, and a production compose file with HTTPS and backups.

## Measured

On the 73-question [Kestrel suite](benchmarks/suites/kestrel-docs), with real local models
(`nomic-embed-text`, `bge-reranker-base`, `qwen2.5:3b`) on a CPU-only GitHub runner:

| | recall@5 | right passage first | MRR |
|---|---|---|---|
| vector search only | 0.966 | 93 % | 0.960 |
| hybrid (vectors + keywords) | 0.983 | 93 % | 0.951 |
| hybrid + reranker (the default) | 0.992 | 98 % | 0.992 |

Answers: 58 of 59 answerable questions answered, **14 of 14 unanswerable ones declined**, citation
recall 0.879. The suite is small and the questions were written with an AI assistant, so read this
as "works with real models", not as a leaderboard result. [What I measured](docs/blog/what-i-measured.md)
has the details and what was not measured.

## Quickstart

```bash
git clone https://github.com/Aschio12/atlas-rag-engine && cd atlas-rag-engine
docker compose up
```

Then open <http://localhost:3000> and sign in with `demo@example.com` / `demo-pass-123`. It runs
small local models with Ollama (no API keys, about 2.2 GB to download once) and loads twelve pages
of made-up product documentation with 73 golden questions. Without models, and much lighter:
`docker compose -f docker-compose.yml -f docker-compose.fake.yml up`. More in the
[quickstart](docs/quickstart.md); for a server see [deploy](docs/guides/deploy.md).

## What it does

| | |
|---|---|
| [Ingestion](docs/guides/ingestion.md) | files, URLs, websites and GitHub repositories; five chunking strategies; a durable job queue |
| [Retrieval](docs/guides/retrieval.md) | dense + sparse search, filters, fusion, reranking, query transforms, saved traces |
| [Answers](docs/guides/answering.md) | citations to the character, streaming, memory, abstention, guardrails |
| [Agents and graph](docs/guides/agents.md) | routing, a corrective agent loop, claim checking, teams, a knowledge graph |
| [Automations](docs/guides/automations.md) | saved agents on a schedule, on new documents or by webhook |
| [Evaluation](docs/guides/evaluation.md) | golden sets, metrics, ablations, a regression gate in CI, cost and tracing |
| [Platform](docs/guides/hardening.md) | workspaces and roles, limits and quotas, a chat widget, an MCP server |

## How a question is answered

```mermaid
flowchart LR
  Q[Question] --> R{Router}
  R -->|lookup| H[Hybrid search<br/>dense + BM25 + graph]
  R -->|multi-hop| A[Agent loop<br/>plan, retrieve, grade]
  A --> H
  H --> F[Fuse and rerank] --> C{Enough evidence?}
  C -->|no| N[I couldn't find this]
  C -->|yes| G[Grounded answer] --> V[Check citations] --> Out[Answer with sources]
```

Documents go the other way: upload, parse, chunk, embed and index, with dense and sparse vectors in
Qdrant and entities in the database. [Architecture](docs/architecture.md) has the whole picture.

## Develop

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make infra            # postgres and qdrant only (low RAM)
alembic upgrade head  # create the schema
uvicorn app.main:app --reload
pytest
```

No Docker and no models? [Walk through the API](docs/guides/api-walkthrough.md).

## Providers

| Interface | Implementations |
|---|---|
| `LLM` | Ollama, OpenAI-compatible (OpenAI, vLLM, LM Studio, OpenRouter), Anthropic, fake |
| `Embedder` | Ollama, OpenAI-compatible, fake |
| `Reranker` | Cohere-compatible API (Cohere, Jina, self-hosted), the configured LLM, local cross-encoder (`pip install .[rerank]`), fake |
| `VectorStore` | Qdrant (REST), in-memory |

## License
MIT
