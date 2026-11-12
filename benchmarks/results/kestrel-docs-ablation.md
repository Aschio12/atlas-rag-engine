# Ablation: readme-ablation

Chunking x retrieval x reranking x agent on the Kestrel suite, with the deterministic fake providers. It shows which choices move the metrics in this setup; it does not show how real embedding models or LLMs behave.

- **suite**: kestrel-docs
- **corpus**: 12 documents from corpus
- **subset**: all questions
- **cells**: 36

## Every configuration

| chunker | retriever | reranker | agent | R@5 | MRR | faith | cite R | abstain | false abst | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| recursive | sparse | off | off | 0.966 | 0.907 | 1.000 | 0.941 | 0.429 | 0.000 | 145 |
| recursive | sparse | off | on | 0.966 | 0.907 | 1.000 | 0.950 | 0.571 | 0.153 | 108 |
| parent-child | sparse | off | off | 0.966 | 0.907 | 1.000 | 0.949 | 0.429 | 0.000 | 78 |
| parent-child | sparse | off | on | 0.966 | 0.907 | 1.000 | 0.902 | 0.500 | 0.051 | 70 |
| fixed | sparse | off | off | 0.898 | 0.850 | 1.000 | 0.966 | 0.429 | 0.000 | 112 |
| fixed | sparse | off | on | 0.898 | 0.850 | 1.000 | 0.884 | 0.500 | 0.051 | 81 |
| recursive | hybrid | off | off | 0.898 | 0.816 | 1.000 | 0.941 | 0.429 | 0.000 | 65 |
| recursive | hybrid | off | on | 0.898 | 0.816 | 1.000 | 0.950 | 0.571 | 0.153 | 84 |
| parent-child | hybrid | off | off | 0.898 | 0.808 | 1.000 | 0.941 | 0.429 | 0.000 | 104 |
| parent-child | hybrid | off | on | 0.898 | 0.808 | 1.000 | 0.902 | 0.500 | 0.051 | 75 |
| recursive | sparse | on | off | 0.932 | 0.796 | 1.000 | 0.907 | 0.429 | 0.000 | 77 |
| recursive | sparse | on | on | 0.932 | 0.796 | 1.000 | 0.950 | 0.571 | 0.153 | 78 |
| parent-child | sparse | on | off | 0.932 | 0.796 | 1.000 | 0.924 | 0.429 | 0.000 | 88 |
| parent-child | sparse | on | on | 0.932 | 0.796 | 1.000 | 0.902 | 0.500 | 0.051 | 93 |
| recursive | dense | on | off | 0.932 | 0.795 | 1.000 | 0.907 | 0.429 | 0.000 | 64 |
| recursive | dense | on | on | 0.932 | 0.795 | 1.000 | 0.950 | 0.571 | 0.153 | 71 |
| recursive | hybrid | on | off | 0.932 | 0.795 | 1.000 | 0.907 | 0.429 | 0.000 | 69 |
| recursive | hybrid | on | on | 0.932 | 0.795 | 1.000 | 0.950 | 0.571 | 0.153 | 64 |
| parent-child | dense | on | off | 0.932 | 0.795 | 1.000 | 0.924 | 0.429 | 0.000 | 77 |
| parent-child | dense | on | on | 0.932 | 0.795 | 1.000 | 0.902 | 0.500 | 0.051 | 68 |
| parent-child | hybrid | on | off | 0.932 | 0.795 | 1.000 | 0.924 | 0.429 | 0.000 | 98 |
| parent-child | hybrid | on | on | 0.932 | 0.795 | 1.000 | 0.902 | 0.500 | 0.051 | 68 |
| fixed | dense | on | off | 0.839 | 0.731 | 1.000 | 0.941 | 0.429 | 0.000 | 98 |
| fixed | dense | on | on | 0.839 | 0.731 | 1.000 | 0.884 | 0.500 | 0.051 | 112 |
| fixed | sparse | on | off | 0.839 | 0.731 | 1.000 | 0.941 | 0.429 | 0.000 | 115 |
| fixed | sparse | on | on | 0.839 | 0.731 | 1.000 | 0.884 | 0.500 | 0.051 | 85 |
| fixed | hybrid | on | off | 0.839 | 0.731 | 1.000 | 0.941 | 0.429 | 0.000 | 76 |
| fixed | hybrid | on | on | 0.839 | 0.731 | 1.000 | 0.884 | 0.500 | 0.051 | 119 |
| fixed | hybrid | off | off | 0.797 | 0.705 | 1.000 | 0.958 | 0.429 | 0.000 | 160 |
| fixed | hybrid | off | on | 0.797 | 0.705 | 1.000 | 0.884 | 0.500 | 0.051 | 66 |
| recursive | dense | off | off | 0.610 | 0.560 | 1.000 | 0.788 | 0.429 | 0.000 | 101 |
| recursive | dense | off | on | 0.610 | 0.560 | 1.000 | 0.950 | 0.571 | 0.153 | 79 |
| parent-child | dense | off | off | 0.610 | 0.558 | 1.000 | 0.890 | 0.429 | 0.000 | 74 |
| parent-child | dense | off | on | 0.610 | 0.558 | 1.000 | 0.902 | 0.500 | 0.051 | 69 |
| fixed | dense | off | off | 0.636 | 0.448 | 1.000 | 0.856 | 0.429 | 0.000 | 58 |
| fixed | dense | off | on | 0.636 | 0.448 | 1.000 | 0.884 | 0.500 | 0.051 | 62 |

Sorted by mrr.

## What each choice is worth on average

Each row averages every configuration that uses that choice.

| axis | choice | R@5 | MRR | faith | cite R | abstain | false abst | p95 ms |
|---|---|---|---|---|---|---|---|---|
| chunker | fixed | 0.808 | 0.699 | 1.000 | 0.909 | 0.464 | 0.025 | 95 |
| chunker | recursive | 0.879 | 0.778 | 1.000 | 0.924 | 0.500 | 0.076 | 84 |
| chunker | parent-child | 0.879 | 0.777 | 1.000 | 0.913 | 0.464 | 0.025 | 80 |
| retriever | dense | 0.760 | 0.648 | 1.000 | 0.898 | 0.476 | 0.042 | 78 |
| retriever | sparse | 0.922 | 0.831 | 1.000 | 0.925 | 0.476 | 0.042 | 94 |
| retriever | hybrid | 0.883 | 0.775 | 1.000 | 0.923 | 0.476 | 0.042 | 87 |
| reranker | off | 0.809 | 0.729 | 1.000 | 0.913 | 0.476 | 0.042 | 88 |
| reranker | on | 0.901 | 0.774 | 1.000 | 0.918 | 0.476 | 0.042 | 84 |
| agent | off | 0.855 | 0.751 | 1.000 | 0.919 | 0.429 | 0.000 | 92 |
| agent | on | 0.855 | 0.751 | 1.000 | 0.912 | 0.524 | 0.085 | 81 |

Best by mrr: **chunker=recursive, retriever=sparse, reranker=off, agent=off** (0.907).
