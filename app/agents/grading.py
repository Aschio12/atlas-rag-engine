"""Grading retrieved passages (Phase 5.3, the "corrective" half of corrective RAG).

Retrieval returns passages that *look* similar to the question, not necessarily ones that help.
Grading asks of each passage: does it contain something needed to answer? A model judges, batch
by batch; when no model is available (or it answers badly) a lexical judgement stands in: the share
of the question's key words the passage contains. The agent uses the grades to decide whether it
has enough to answer or should try again, differently (rewrite the query, widen the search, use
another source).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from app.generate import prompts
from app.generate.confidence import coverage
from app.providers.base import LLM, ChatMessage
from app.providers.errors import ProviderError
from app.retrieve.types import ContextBlock

BATCH = 8
PASSAGE_CHARS = 600
LEXICAL_RELEVANT = 0.34  # share of the question's key words a passage needs to count, w/o a model
ENOUGH_SCORE = 0.5


@dataclass(frozen=True)
class Grade:
    label: str
    relevant: bool
    score: float
    method: Literal["model", "lexical"]


@dataclass(frozen=True)
class Assessment:
    relevant: int
    total: int
    best: float
    enough: bool


def lexical_grade(question: str, block: ContextBlock) -> Grade:
    cover = coverage(question, [block])
    score = 0.0 if cover is None else cover
    return Grade(block.label, score >= LEXICAL_RELEVANT, score, "lexical")


def _parse(text: str) -> dict[int, tuple[bool, float]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        rows = json.loads(match.group(0)).get("grades", [])
    except (ValueError, AttributeError):
        return {}
    out: dict[int, tuple[bool, float]] = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            n = int(row["id"])
            score = min(max(float(row.get("score", 1.0 if row.get("relevant") else 0.0)), 0.0), 1.0)
            out[n] = (bool(row.get("relevant", score >= 0.5)), score)
        except (KeyError, TypeError, ValueError):
            continue
    return out


async def grade_blocks(
    llm: LLM | None, question: str, blocks: list[ContextBlock]
) -> tuple[list[Grade], int]:
    """A grade per block, in order, and how many model calls it took. Blocks the model skipped
    are graded lexically, so the result always covers every block."""
    grades: dict[str, Grade] = {}
    calls = 0
    if llm is not None:
        prompt = prompts.get("grade")
        for start in range(0, len(blocks), BATCH):
            batch = blocks[start : start + BATCH]
            listing = "\n\n".join(
                f"[{i}] {' '.join(b.text.split())[:PASSAGE_CHARS]}" for i, b in enumerate(batch, 1)
            )
            try:
                response = await llm.complete(
                    [ChatMessage("user", prompt.render(question=question, passages=listing))],
                    temperature=0.0,
                    max_tokens=60 + 30 * len(batch),
                )
            except ProviderError:
                break  # the model is down: the rest is graded lexically
            calls += 1
            parsed = _parse(response.text)
            for i, block in enumerate(batch, 1):
                if i in parsed:
                    relevant, score = parsed[i]
                    grades[block.label] = Grade(block.label, relevant, score, "model")
    return [grades.get(b.label) or lexical_grade(question, b) for b in blocks], calls


def assess(grades: list[Grade], *, min_relevant: int = 1) -> Assessment:
    relevant = [g for g in grades if g.relevant]
    best = max((g.score for g in grades), default=0.0)
    return Assessment(
        relevant=len(relevant),
        total=len(grades),
        best=best,
        enough=len(relevant) >= min_relevant and best >= ENOUGH_SCORE,
    )
