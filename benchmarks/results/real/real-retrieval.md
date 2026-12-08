# Ablation: real-models-retrieval

Retrieval only, with real models: nomic-embed-text embeddings (Ollama) and the BAAI/bge-reranker-base cross-encoder. Run by the Benchmark workflow; no answers are generated.

- **suite**: kestrel-docs
- **corpus**: 12 documents from corpus
- **subset**: all questions
- **cells**: 6

## Every configuration

| retriever | reranker | R@5 | MRR | faith | cite R | abstain | false abst | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | on | 0.992 | 0.992 | - | - | - | - | - |
| sparse | on | 0.992 | 0.992 | - | - | - | - | - |
| hybrid | on | 0.992 | 0.992 | - | - | - | - | - |
| hybrid | off | 0.983 | 0.951 | - | - | - | - | - |
| dense | off | 0.966 | 0.960 | - | - | - | - | - |
| sparse | off | 0.966 | 0.907 | - | - | - | - | - |

Sorted by recall@5.

## What each choice is worth on average

Each row averages every configuration that uses that choice.

| axis | choice | R@5 | MRR | faith | cite R | abstain | false abst | p95 ms |
|---|---|---|---|---|---|---|---|---|
| retriever | dense | 0.979 | 0.976 | - | - | - | - | - |
| retriever | sparse | 0.979 | 0.949 | - | - | - | - | - |
| retriever | hybrid | 0.987 | 0.971 | - | - | - | - | - |
| reranker | off | 0.972 | 0.939 | - | - | - | - | - |
| reranker | on | 0.992 | 0.992 | - | - | - | - | - |

Best by recall@5: **retriever=dense, reranker=on** (0.992).
