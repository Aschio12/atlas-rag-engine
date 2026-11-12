"""Drafting golden questions with a model (Phase 6.1): "LLM-generated, then human-reviewed".

The model reads one passage (or two from different documents, for a question that needs both) and
writes a question, a short reference answer and the exact sentences the answer rests on. Those
quotes become the evidence, and they are checked: a quote that is not word for word in its passage
is thrown away along with its question, so the evidence phrases can be trusted even though the
model wrote them. A question that just repeats its quote is thrown away too.

Everything produced is marked `source: generated, reviewed: false`. Runs can be limited to reviewed
questions, and a person flips the flag after reading the question and checking the reference.
There is no generator for unanswerable questions: a model cannot know what the documents leave out.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select

from app.eval.golden import MAX_PHRASE, MAX_QUESTION, EvalItem
from app.eval.runner import EvalEnv
from app.generate import prompts
from app.providers.base import ChatMessage
from app.providers.errors import ProviderError
from app.retrieve.bench import Evidence, _normalise, _squash

MIN_PASSAGE_CHARS = 120
PASSAGE_CHARS = 1500


@dataclass(frozen=True)
class Passage:
    document: str
    text: str


async def sample_passages(env: EvalEnv, seed: int = 0) -> list[Passage]:
    from app.db.models import Chunk, Document

    rows = await env.session.execute(
        select(Chunk, Document)
        .join(Document, Document.id == Chunk.document_id)
        .where(Document.collection_id.in_([c.id for c in env.collections]))
    )
    passages = [
        Passage(d.title, c.text)
        for c, d in rows
        if (c.meta or {}).get("kind", "chunk") != "parent" and len(c.text) >= MIN_PASSAGE_CHARS
    ]
    # a stable pseudo-random order: the same seed gives the same sample
    return sorted(passages, key=lambda p: hashlib.sha256(f"{seed}:{p.text}".encode()).hexdigest())


def _parse(reply: str) -> dict | None:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _validated(
    data: dict | None, passages: Sequence[Passage]
) -> tuple[str, str, list[Evidence]] | None:
    """(question, reference, evidence) if the model's reply holds up, else None."""
    if not data:
        return None
    question = " ".join(str(data.get("question", "")).split())
    reference = " ".join(str(data.get("reference", "")).split())[:600]
    quotes = data.get("quotes")
    if not 8 <= len(question) <= MAX_QUESTION or not isinstance(quotes, list) or not quotes:
        return None
    evidence: list[Evidence] = []
    for quote in quotes:
        try:
            passage = passages[int(quote["passage"]) - 1]
            sentence = " ".join(str(quote["sentence"]).split())
        except (KeyError, TypeError, ValueError, IndexError):
            return None
        if not 12 <= len(sentence) <= MAX_PHRASE or _squash(sentence) not in _squash(passage.text):
            return None  # not word for word in the passage: the model made it up
        if _normalise(sentence) in _normalise(question):
            return None  # the question gives its own answer away
        evidence.append(Evidence(passage.document, sentence))
    if len({(e.document, e.contains) for e in evidence}) != len(evidence):
        return None
    return question, reference, evidence


async def _draft(env: EvalEnv, passages: Sequence[Passage]):
    kind = "a passage" if len(passages) == 1 else "two passages from different documents"
    shown = "\n\n".join(
        f'<passage number="{i}" document="{p.document}">\n{p.text[:PASSAGE_CHARS]}\n</passage>'
        for i, p in enumerate(passages, start=1)
    )
    reply = await env.providers.llm.complete(
        [ChatMessage("user", prompts.get("eval_generate").render(kind=kind, passages=shown))],
        temperature=0.4,
        max_tokens=400,
    )
    return _validated(_parse(reply.text), passages)


async def generate_items(
    env: EvalEnv, count: int, *, multi: int = 0, seed: int = 0, prefix: str = "g"
) -> tuple[list[EvalItem], int]:
    """Up to `count` single-passage and `multi` two-passage questions, and how many drafts were
    thrown away. Stops early when the passages run out."""
    passages = await sample_passages(env, seed)
    items: list[EvalItem] = []
    rejected = 0
    used = 0
    for _ in range(count):
        if used >= len(passages):
            break
        chosen = [passages[used]]
        used += 1
        item = await _make(env, chosen, f"{prefix}{len(items) + 1:02d}", "generated")
        if item:
            items.append(item)
        else:
            rejected += 1
    for _ in range(multi):
        pair = _pair(passages, used)
        if pair is None:
            break
        used += 1
        item = await _make(env, list(pair), f"{prefix}{len(items) + 1:02d}", "multi")
        if item:
            items.append(item)
        else:
            rejected += 1
    return items, rejected


def _pair(passages: Sequence[Passage], start: int) -> tuple[Passage, Passage] | None:
    for i in range(start, len(passages)):
        for j in range(i + 1, len(passages)):
            if passages[i].document != passages[j].document:
                return passages[i], passages[j]
    return None


async def _make(env: EvalEnv, chosen: Sequence[Passage], item_id: str, tag: str) -> EvalItem | None:
    try:
        drafted = await _draft(env, chosen)
    except ProviderError:
        return None
    if drafted is None:
        return None
    question, reference, evidence = drafted
    return EvalItem(
        id=item_id,
        question=question,
        evidence=tuple(evidence),
        reference=reference,
        tag=tag,
        source="generated",
        reviewed=False,
    )
