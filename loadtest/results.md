# Load test results

100 requests per endpoint, 5 at a time, on a 4-core laptop. **Fake LLM and embedding providers,
in-memory vector store, SQLite**: these numbers measure the engine's own overhead (routing,
retrieval, assembling, citations), not a model. A real model adds its own time to every answer.

| endpoint | requests | errors | p50 ms | p95 ms | per second | budget p50 / p95 |
|---|---|---|---|---|---|---|
| search | 100 | 0 | 125.2 | 303.1 | 34.3 | 300 / 800 |
| answer | 100 | 0 | 160.9 | 334.1 | 28.1 | 800 / 2000 |

All budgets met. Reproduce with `python loadtest/run.py` (see the file's header).
