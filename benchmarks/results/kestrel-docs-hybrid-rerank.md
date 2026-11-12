# Evaluation: kestrel-docs / hybrid-rerank

- **corpus**: 12 documents from corpus
- **subset**: all questions
- **llm**: fake:fake-llm
- **embedding**: fake:fake-embed
- **reranker**: fake:fake-rerank
- **vector store**: memory
- **questions**: 73 (59 answerable, 14 unanswerable, 0 errors)

## Retrieval

Over the 59 answerable questions.

|  | @1 | @3 | @5 |
|---|---|---|---|
| recall | 0.610 | 0.873 | 0.932 |
| precision | 0.678 | 0.350 | 0.227 |
| nDCG | 0.678 | 0.779 | 0.803 |

MRR **0.795**, hit@1 0.678

## Answers

Quality metrics are over the 59 answerable questions that were answered.

| metric | value |
|---|---|
| faithfulness | 1.000 |
| answer relevancy | 0.453 |
| context precision | 0.732 |
| context recall | 0.983 |
| citation precision | 0.551 |
| citation recall | 0.907 |
| answer correctness | 0.418 |
| answered when answerable | 1.000 |
| abstained when unanswerable | 0.429 |

## Cost and latency

| metric | value |
|---|---|
| latency p50 (ms) | 59.3 |
| latency p95 (ms) | 106.7 |
| prompt tokens / question | 1048 |
| completion tokens / question | 28.07 |
| cost / question | not known (no prices configured for this model) |

## By question type

| type | n | mrr | recall@5 | faithfulness | abstention_rate |
|---|---|---|---|---|---|
| keyword | 18 | 0.96 | 1.00 | 1.00 | - |
| multi | 16 | 0.78 | 0.94 | 1.00 | - |
| near-miss | 8 | - | - | - | 0.00 |
| paraphrase | 25 | 0.69 | 0.88 | 1.00 | - |
| unanswerable | 6 | - | - | - | 1.00 |

## Look at: not found in the top results (4)

- `p01` (paraphrase): How long do I have to ask for my money back?
- `p02` (paraphrase): How often should I change my API keys?
- `p03` (paraphrase): What happens to my data after I cancel?
- `m05` (multi): How durable is stored data and can it be replicated to another region?

## Look at: wrongly answered (should have abstained) (8)

- `u03` (near-miss): Does Kestrel support Kubernetes clusters?
- `u05` (near-miss): What does the Enterprise plan cost in euros?
- `u07` (near-miss): Is there a Singapore region?
- `u09` (near-miss): What is the maximum number of instances an organization can run?
- `u10` (near-miss): How do I configure GPU instances?
- `u12` (near-miss): What is the phone number of Kestrel support?
- `u13` (near-miss): What credit do I get if uptime drops below the commitment?
- `u14` (near-miss): Who is the CEO of Kestrel Cloud?
