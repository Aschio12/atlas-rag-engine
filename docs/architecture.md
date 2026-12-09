# Architecture

```mermaid
flowchart LR
  studio[Studio<br/>Next.js] --> api
  widget[Chat widget<br/>on your site] --> api
  mcp[MCP clients] --> api
  subgraph engine [Engine]
    api[FastAPI] --- worker[Ingestion worker]
    api --- scheduler[Automation scheduler]
  end
  api --> db[(Postgres<br/>data, job queue, graph)]
  worker --> db
  api --> qdrant[(Qdrant<br/>dense + sparse vectors)]
  worker --> qdrant
  worker --> blobs[(Files on disk)]
  api --> models[Model providers<br/>Ollama, OpenAI, Anthropic]
  worker --> models
```

The worker and the scheduler run inside the API process, so a small server has one engine process
to run. The database is the source of truth; the vector index can be rebuilt from it.

## A document

```
upload / URL / website / GitHub -> validate -> store -> job queue
   -> parse -> chunk -> enrich -> embed -> index -> ready
```

## A question

```
question -> workspace rules -> (agent only: route, plan)
   -> dense search + sparse search (+ graph) -> fuse -> rerank -> assemble context
   -> enough evidence? no: say so. yes: generate, check citations -> answer with sources
```

## Code map

| Folder | What is in it |
|---|---|
| `app/api` | one module per resource; every workspace route checks the caller's role |
| `app/ingest` | queue, worker, parsers, chunkers, enrichment, indexing, connectors |
| `app/retrieve` | search, fusion, reranking, query transforms, context assembly |
| `app/generate` | prompts, citations, confidence, guardrails, conversation memory |
| `app/agents`, `app/graph` | the agent loop and teams; the knowledge graph |
| `app/eval` | golden sets, metrics, reports, the CI gate |
| `app/providers` | model and vector-store adapters, and the fakes |
| `app/core` | settings, auth, limits, quotas, errors, tracing |
