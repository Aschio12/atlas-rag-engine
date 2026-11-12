"""Generation metrics (Phase 6.3), RAGAS-style, computed on one answer at a time.

They follow the definitions in the RAGAS paper and library but are our own code: no `ragas`
package, no LangChain, so they run in the CLI and CI with the fake providers and a small memory
footprint. Numbers are therefore not comparable with numbers published by RAGAS.

* **faithfulness**: the share of the answer's claims that its context supports (`judges`).
* **answer relevancy**: is the answer on topic for the question (`judges`).
* **context precision**: of the passages handed to the model, how many carry the evidence, with
  higher ranks counting more (average precision over the relevant passages).
* **context recall**: the share of the evidence that reached the model at all.
* **citation precision / recall** (our own): of the sources the answer cites, how many carry the
  evidence; and how much of the evidence the cited sources cover. An answer that abstains is not
  scored here; an answer that cites nothing scores 0 on both, since it cannot be checked.
* **answer correctness**: token F1 between the answer and the reference, ignoring citation marks,
  stop words and case. Crude (a right answer in other words scores low) but cheap and stable.
* **abstention**: for unanswerable questions, did it decline; for answerable ones, did it answer.

Evidence is judged by the same rule as retrieval: a passage satisfies an evidence item if it comes
from the named document and contains the phrase.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from app.generate.citations import MARKER
from app.ingest.enrichment.language import ALL_STOPWORDS
from app.retrieve.bench import Evidence, satisfies


class _Source:
    """What `satisfies` reads from a source dict: its document title and its text."""

    def __init__(self, source: dict[str, Any]):
        self.title = source.get("title", "")
        self.text = source.get("text", "")


def strip_markers(answer: str) -> str:
    return " ".join(MARKER.sub("", answer).split())


def covered_evidence(sources: Sequence[dict[str, Any]], evidence: Sequence[Evidence]) -> set[int]:
    """Indexes of the evidence items some source satisfies."""
    found: set[int] = set()
    for source in sources:
        s = _Source(source)
        found |= {i for i, e in enumerate(evidence) if satisfies(s, e)}  # type: ignore[arg-type]
    return found


def relevance_of(sources: Sequence[dict[str, Any]], evidence: Sequence[Evidence]) -> list[bool]:
    return [
        any(satisfies(_Source(s), e) for e in evidence)  # type: ignore[arg-type]
        for s in sources
    ]


def context_precision(sources: Sequence[dict[str, Any]], evidence: Sequence[Evidence]) -> float:
    """Average of precision@k taken at each relevant source (0 when none is relevant)."""
    relevant = relevance_of(sources, evidence)
    total = sum(relevant)
    if not total:
        return 0.0
    seen, score = 0, 0.0
    for rank, hit in enumerate(relevant, start=1):
        if hit:
            seen += 1
            score += seen / rank
    return score / total


def context_recall(sources: Sequence[dict[str, Any]], evidence: Sequence[Evidence]) -> float:
    return len(covered_evidence(sources, evidence)) / len(evidence)


def citation_scores(
    answer: dict[str, Any], evidence: Sequence[Evidence]
) -> tuple[float, float] | None:
    """(precision, recall) of the answer's citations, or None if it did not answer."""
    if answer.get("abstained") or answer.get("refused"):
        return None
    by_label = {s["label"]: s for s in answer.get("sources", [])}
    labels = dict.fromkeys(c["label"] for c in answer["citations"])
    cited = [by_label[label] for label in labels if label in by_label]
    if not cited:
        return 0.0, 0.0
    relevant = relevance_of(cited, evidence)
    return sum(relevant) / len(cited), len(covered_evidence(cited, evidence)) / len(evidence)


_WORDS = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t for t in _WORDS.findall(strip_markers(text).casefold()) if t not in ALL_STOPWORDS]


def token_f1(answer: str, reference: str) -> float:
    """F1 over the words the two texts share (each counted as often as it appears in both)."""
    a, r = _tokens(answer), _tokens(reference)
    if not a or not r:
        return 0.0
    remaining = list(r)
    common = 0
    for token in a:
        if token in remaining:
            remaining.remove(token)
            common += 1
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(r)
    return 2 * precision * recall / (precision + recall)
