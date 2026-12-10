# Evaluation: kestrel-docs / real-answers

- **corpus**: 12 documents from corpus
- **subset**: all questions
- **llm**: ollama:qwen2.5:3b
- **embedding**: ollama:nomic-embed-text
- **reranker**: local:BAAI/bge-reranker-base
- **vector store**: memory
- **questions**: 73 (59 answerable, 14 unanswerable, 0 errors)

## Retrieval

Over the 59 answerable questions.

|  | @1 | @3 | @5 |
|---|---|---|---|
| recall | 0.881 | 0.983 | 0.992 |
| precision | 0.983 | 0.395 | 0.241 |
| nDCG | 0.983 | 0.962 | 0.964 |

MRR **0.992**, hit@1 0.983

## Answers

Quality metrics are over the 58 answerable questions that were answered.

| metric | value |
|---|---|
| faithfulness | 1.000 |
| answer relevancy | 0.833 |
| context precision | 0.934 |
| context recall | 1.000 |
| citation precision | 0.757 |
| citation recall | 0.879 |
| answer correctness | 0.655 |
| answered when answerable | 0.983 |
| abstained when unanswerable | 1.000 |

## Cost and latency

| metric | value |
|---|---|
| latency p50 (ms) | 2.084e+04 |
| latency p95 (ms) | 2.549e+04 |
| prompt tokens / question | 1621 |
| completion tokens / question | 30.86 |
| cost / question | not known (no prices configured for this model) |

## By question type

| type | n | mrr | recall@5 | faithfulness | abstention_rate |
|---|---|---|---|---|---|
| keyword | 18 | 1.00 | 1.00 | 1.00 | - |
| multi | 16 | 0.97 | 0.97 | 1.00 | - |
| near-miss | 8 | - | - | - | 1.00 |
| paraphrase | 25 | 1.00 | 1.00 | 1.00 | - |
| unanswerable | 6 | - | - | - | 1.00 |

## Look at: wrongly abstained (1)

- `p09` (paraphrase): Can I move my project to a different region later?
