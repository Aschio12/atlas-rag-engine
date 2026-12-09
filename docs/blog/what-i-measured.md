# What I measured: hybrid vs graph vs agentic RAG

Every RAG framework says hybrid search, reranking and agents make answers better. I built all of
them into Atlas and measured them on the same questions, first with deterministic stand-in models
and then with real ones. The real models changed the story, and the corpus turned out to be too
easy to separate the methods.

## The test

- **Documents:** twelve short pages of documentation for a made-up cloud product, "Kestrel".
- **Questions:** 73 golden questions. 18 keyword lookups ("What does error AUTH-4012 mean?"),
  25 paraphrases, 16 that need two facts, 6 unrelated to the product and 8 near-misses: about
  the product, but the pages don't say ("Is there a Singapore region?").
- Each answerable question names the document and the phrase that answers it, so the scores
  survive a change of chunking. I wrote the questions with an AI assistant; the evidence phrases
  are checked by machine, the questions have not been reviewed by a second person.
- **Metrics:** recall@k and MRR for retrieval; faithfulness, citation recall and abstention for
  answers. Definitions are in the [evaluation guide](../guides/evaluation.md).

## Round 1: stand-in models, 36 configurations

CI can't pay for a model on every pull request, so Atlas has deterministic stand-ins: the embedder
is a hashed bag of words and the "model" copies the best-matching sentences. With them I ran every
combination of three chunkers, three retrievers, reranking on or off and the agent on or off.

| choice (averaged over the other axes) | recall@5 | MRR |
|---|---|---|
| retriever: dense | 0.760 | 0.648 |
| retriever: sparse (keywords) | 0.922 | 0.831 |
| retriever: hybrid | 0.883 | 0.775 |
| reranker: off / on | 0.809 / 0.901 | 0.729 / 0.774 |
| chunker: fixed / recursive / parent-child | 0.808 / 0.879 / 0.879 | 0.699 / 0.778 / 0.777 |
| agent: off / on | 0.855 / 0.855 | 0.751 / 0.751 |

Taken at face value: keywords beat meaning, and reranking is worth ten points. But a bag-of-words
"embedding" is just a worse keyword search, so of course keywords won. These numbers are good for
one thing: catching a change that breaks retrieval. That is what the CI gate uses them for.

## Round 2: real models

The same suite, retrieval only, with `nomic-embed-text` embeddings and the `BAAI/bge-reranker-base`
cross-encoder, on a GitHub Actions runner with no GPU ([workflow](https://github.com/Aschio12/atlas-rag-engine/blob/main/.github/workflows/benchmark.yml)):

| retriever | reranker | recall@1 | recall@5 | hit@1 | MRR |
|---|---|---|---|---|---|
| dense | off | 0.831 | 0.966 | 0.932 | 0.960 |
| sparse | off | 0.763 | 0.966 | 0.864 | 0.907 |
| hybrid | off | 0.831 | 0.983 | 0.932 | 0.951 |
| any of the three | on | 0.881 | 0.992 | 0.983 | 0.992 |

What changed:

- **Meaning-based search went from worst to fine** (recall@5 0.760 to 0.966). The round 1 ranking
  was an artefact of the stand-in.
- **Hybrid found the most** before reranking (0.983 vs 0.966), but on 59 answerable questions that
  is one question's worth of evidence.
- **The reranker mattered most for the first result.** The right passage came first for 93 % of
  questions with dense search and 98 % after reranking, whichever search fed it.

## What I didn't measure (yet)

- **The knowledge graph** was not in either round's matrix. It runs and is tested, but whether it
  helps answers here is unmeasured.
- **The agent with a real model.** On a CPU runner a 3B model takes long enough per call that the
  agent's planning and grading would take hours for 73 questions. With the stand-ins it changed
  nothing in retrieval and declined more often, both rightly and wrongly.

## Answers from a small local model

Then answers: hybrid search, reranked, and `qwen2.5:3b` on Ollama writing the answer, still on a
CPU runner (about 21 seconds per answer).

| metric | value |
|---|---|
| answered when the documents had the answer | 58 of 59 |
| declined when they didn't (8 near-misses, 6 unrelated) | 14 of 14 |
| citation recall (the cited sources hold the evidence) | 0.879 |
| citation precision | 0.757 |
| answer correctness (word overlap with the reference) | 0.655 |
| faithfulness (lexical judge) | 1.000 |

The abstention result is the one I care most about: it never invented a Singapore region. The one
wrong refusal was "Can I move my project to a different region later?", where the page says the
region "cannot be changed later" in other words. Faithfulness of 1.000 is less impressive than it
looks: the lexical judge only checks that the answer's words appear in the sources, and a 3B model
answering in one or two sentences mostly copies them. An LLM judge would be stricter.

An earlier run with the even smaller `qwen2.5:1.5b` often left out citations altogether, which is
why the one-command demo uses the 3B model.

## What I take from it

1. **Measure with the models you will ship.** The stand-ins pointed the wrong way on the most basic
   question, meaning versus keywords.
2. **A reranker is the cheapest win.** It runs on a CPU and made the first passage right almost
   every time, whatever search fed it.
3. **Twelve pages is too easy.** Every real configuration found the evidence for nearly every
   question. To tell hybrid, graph and agent apart I need a bigger corpus with more look-alike
   passages and harder two-part questions. That is the next benchmark.

## Run it yourself

```bash
atlas eval ablate --suite benchmarks/suites/kestrel-docs --matrix benchmarks/matrices/readme.yaml
# with real models (Ollama running, pip install .[rerank]):
atlas eval ablate --suite benchmarks/suites/kestrel-docs \
  --matrix benchmarks/matrices/real-models.yaml --use-env
```

Full reports: [stand-in ablation](https://github.com/Aschio12/atlas-rag-engine/blob/main/benchmarks/results/kestrel-docs-ablation.md),
[real retrieval](https://github.com/Aschio12/atlas-rag-engine/blob/main/benchmarks/results/real/real-retrieval.md),
[real answers](https://github.com/Aschio12/atlas-rag-engine/blob/main/benchmarks/results/real/real-answers.md).
