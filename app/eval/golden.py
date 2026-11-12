"""Golden sets (Phase 6.1): questions with known answers.

One question per line of a JSONL file (the same shape the Phase 3 benchmark reads, with a few more
fields), or one row per question in the database:

    {"id": "p01", "tag": "paraphrase", "smoke": true,
     "question": "How long do I have to ask for my money back?",
     "evidence": [{"document": "billing", "contains": "request a refund within 30 days"}],
     "reference": "Within 30 days of a charge, for plan fees but not metered usage."}

    {"id": "u03", "tag": "near-miss", "answerable": false,
     "question": "Is there a Singapore region?", "evidence": []}

* **evidence** says where the answer is: a document (by name) and a phrase a retrieved passage must
  contain. Judging by phrase instead of by chunk id keeps the numbers valid when the chunking
  changes, which is what the ablation matrix varies.
* **answerable: false** marks a question the documents cannot answer; the right behaviour is to
  abstain. "Near-miss" questions are about the product but not covered, the hard kind.
* **reference** is a short correct answer, used for the answer-correctness metric.
* **source** is how the question came to be: `hand` (written by hand, not drafted by the
  generator), `generated` (drafted by a model from a passage) or `feedback` (a thumbs-down answer
  someone turned into a test).
  **reviewed** says whether a person has checked it; model-written questions start unreviewed and
  runs can be limited to reviewed ones.
* **smoke** marks the small subset the CI regression gate runs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.retrieve.bench import Evidence, GoldenItem, _normalise, _squash

SOURCES = ("hand", "generated", "feedback")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
MAX_QUESTION = 1000
MAX_REFERENCE = 2000
MAX_EVIDENCE = 8
MAX_DOCUMENT = 200
MAX_PHRASE = 1000
MAX_TAG = 40


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    evidence: tuple[Evidence, ...] = ()
    answerable: bool = True
    reference: str = ""
    tag: str = ""
    source: str = "hand"
    reviewed: bool = True
    smoke: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "tag": self.tag, "question": self.question}
        if not self.answerable:
            out["answerable"] = False
        out["evidence"] = [{"document": e.document, "contains": e.contains} for e in self.evidence]
        if self.reference:
            out["reference"] = self.reference
        if self.source != "hand":
            out["source"] = self.source
        if not self.reviewed:
            out["reviewed"] = False
        if self.smoke:
            out["smoke"] = True
        return out

    def golden(self) -> GoldenItem:
        """The Phase 3 shape (answerable questions only), for retrieval scoring."""
        return GoldenItem(self.id, self.question, self.evidence, self.tag)

    @property
    def reference_text(self) -> str:
        """The reference answer, or what the evidence says when none was written."""
        return self.reference or " ".join(e.contains for e in self.evidence)


def _text(raw: dict[str, Any], key: str, limit: int, *, required: bool = False) -> str:
    value = raw.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text")
    value = " ".join(value.split())
    if required and not value:
        raise ValueError(f"{key} is required")
    if len(value) > limit:
        raise ValueError(f"{key} is longer than {limit} characters")
    return value


def parse_item(raw: Any) -> EvalItem:
    """Validate one question (a decoded JSON object). Raises ValueError saying what is wrong."""
    if not isinstance(raw, dict):
        raise ValueError("a question is a JSON object")
    item_id = raw.get("id")
    if not isinstance(item_id, str) or not _ID.match(item_id):
        raise ValueError("id must be 1 to 64 letters, digits, dots, dashes or underscores")
    question = _text(raw, "question", MAX_QUESTION, required=True)
    if len(question) < 3:
        raise ValueError("question is too short")
    answerable = raw.get("answerable", True)
    if not isinstance(answerable, bool):
        raise ValueError("answerable must be true or false")
    evidence_raw = raw.get("evidence", [])
    if not isinstance(evidence_raw, list) or len(evidence_raw) > MAX_EVIDENCE:
        raise ValueError(f"evidence is a list of at most {MAX_EVIDENCE} items")
    evidence = []
    for e in evidence_raw:
        if not isinstance(e, dict):
            raise ValueError("an evidence item has a document and a phrase")
        evidence.append(
            Evidence(
                _text(e, "document", MAX_DOCUMENT, required=True),
                _text(e, "contains", MAX_PHRASE, required=True),
            )
        )
    if answerable and not evidence:
        raise ValueError("an answerable question needs at least one evidence item")
    if not answerable and evidence:
        raise ValueError("an unanswerable question has no evidence")
    source = raw.get("source", "hand")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {', '.join(SOURCES)}")
    reviewed, smoke = raw.get("reviewed", True), raw.get("smoke", False)
    if not isinstance(reviewed, bool) or not isinstance(smoke, bool):
        raise ValueError("reviewed and smoke must be true or false")
    return EvalItem(
        id=item_id,
        question=question,
        evidence=tuple(evidence),
        answerable=answerable,
        reference=_text(raw, "reference", MAX_REFERENCE),
        tag=_text(raw, "tag", MAX_TAG),
        source=source,
        reviewed=reviewed,
        smoke=smoke,
    )


def parse_lines(text: str, name: str = "golden set") -> list[EvalItem]:
    """JSONL to questions. Errors name the line; ids must be unique."""
    items: list[EvalItem] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(parse_item(json.loads(line)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} line {number}: {exc}") from None
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"{name}: the id {item.id!r} appears more than once")
        seen.add(item.id)
    return items


def load_items(path: Path) -> list[EvalItem]:
    return parse_lines(path.read_text(encoding="utf-8"), path.name)


def dump_lines(items: Iterable[EvalItem]) -> str:
    return "".join(json.dumps(i.to_dict(), ensure_ascii=False) + "\n" for i in items)


def select(
    items: list[EvalItem], *, smoke: bool = False, reviewed_only: bool = False
) -> list[EvalItem]:
    chosen = [i for i in items if (i.smoke or not smoke) and (i.reviewed or not reviewed_only)]
    if not chosen:
        raise ValueError("no questions are left after filtering")
    return chosen


def check_against_corpus(items: list[EvalItem], corpus: Path) -> list[str]:
    """Problems with the evidence, for every item: a document that is not in the corpus, or a
    phrase that is not in it. (A typo here would silently make a question unanswerable.)"""
    texts: dict[str, str] = {}
    for path in sorted(corpus.glob("*.md")):
        texts[_normalise(path.stem)] = _squash(path.read_text(encoding="utf-8"))
    problems = []
    for item in items:
        for e in item.evidence:
            doc = texts.get(_normalise(e.document))
            if doc is None:
                problems.append(f"{item.id}: no document named {e.document!r}")
            elif _squash(e.contains) not in doc:
                problems.append(f"{item.id}: {e.document!r} does not contain {e.contains!r}")
    return problems


def summarise(items: list[EvalItem]) -> dict[str, Any]:
    tags: dict[str, int] = {}
    for i in items:
        tags[i.tag or "untagged"] = tags.get(i.tag or "untagged", 0) + 1
    return {
        "questions": len(items),
        "answerable": sum(i.answerable for i in items),
        "unanswerable": sum(not i.answerable for i in items),
        "unreviewed": sum(not i.reviewed for i in items),
        "smoke": sum(i.smoke for i in items),
        "by_tag": dict(sorted(tags.items())),
        "by_source": {s: sum(i.source == s for i in items) for s in SOURCES},
    }
