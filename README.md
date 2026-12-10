# Atlas RAG Engine

Backend of **Atlas**, a multi-workspace RAG platform: hybrid retrieval (BM25 + dense + RRF),
reranking, a knowledge graph, an agent for multi-step questions, citation-grounded answers and a
built-in evaluation harness. The web app is
[atlas-rag-studio](https://github.com/Aschio12/atlas-rag-studio).

**[Documentation](https://aschio12.github.io/atlas-rag-engine/)** ·
[Releases](https://github.com/Aschio12/atlas-rag-engine/releases) ·
[Changelog](CHANGELOG.md) · [Security](SECURITY.md)

> **Status:** 0.11.0. Phases 1 to 11 are built and tested with deterministic stand-in models. How
> good the answers are with real models has not been measured.

## Quickstart

```bash
git clone https://github.com/Aschio12/atlas-rag-engine && cd atlas-rag-engine
docker compose up
```

Then open <http://localhost:3000> and sign in with `demo@example.com` / `demo-pass-123`. It runs
small local models with Ollama (no API keys, about 1.3 GB to download once) and loads twelve pages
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

```
Ingest -> Parse -> Chunk -> Embed -> Vector store (dense + sparse) + knowledge graph
Query  -> Router -> Rewrite/HyDE -> Hybrid retrieve -> Rerank -> Grounded answer + citations
                 \-> Agent loop (plan, retrieve, reflect) for multi-hop questions
Eval   -> Golden sets, RAGAS-style metrics, regression gate in CI
```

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
