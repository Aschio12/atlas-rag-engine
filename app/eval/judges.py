"""Judging faithfulness and answer relevancy (Phase 6.3).

Both RAGAS metrics normally need a strong LLM as a judge. Here a judge is one of two things:

* `LexicalJudge`: deterministic and free. A claim counts as supported when enough of its content
  words occur in the context; relevancy is the embedding similarity of question and answer. It
  runs with the fake providers (CI) and needs no model. It is blunt: a faithful paraphrase can
  score low, a copied sentence from the wrong place high.
* `LLMJudge`: the RAGAS way. The model gives a verdict for every claim of the answer, and
  relevancy is the similarity of the question to questions the model writes from the answer. If
  the model is down or answers badly the lexical judge steps in for that answer, and the result
  says so (`method`), so a report never mixes the two without showing it.

The model is told that context and answer are untrusted and to judge against the context only.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from app.eval.gen_metrics import strip_markers
from app.generate import prompts
from app.generate.citations import MARKER, _is_substantive, sentences, support_of
from app.providers.base import LLM, ChatMessage, Embedder
from app.providers.errors import ProviderError

_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")
_LIST_MARK = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")
CLAIM_SUPPORTED = 0.6  # share of a claim's content words the context must contain (lexical)
MAX_CLAIMS = 12
CONTEXT_CHARS = 6000
QUESTIONS = 3


@dataclass(frozen=True)
class Faithfulness:
    score: float | None  # None: the answer made no claims to check
    claims: int
    supported: int
    method: str
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True)
class Relevancy:
    score: float
    method: str


def claims_of(answer: str) -> list[str]:
    """The checkable statements of an answer: its substantive sentences, without list marks or
    citation markers."""
    out = []
    for sentence in sentences(answer):
        if _is_substantive(sentence):
            plain = _LIST_MARK.sub("", " ".join(MARKER.sub("", sentence).split()))
            out.append(_BEFORE_PUNCT.sub(r"\1", plain))
    return out[:MAX_CLAIMS]


def cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return max(0.0, min(1.0, sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)))


class LexicalJudge:
    name = "lexical"

    def __init__(self, embedder: Embedder):
        self._embedder = embedder

    async def faithfulness(self, answer: str, context: list[str]) -> Faithfulness:
        claims = claims_of(answer)
        if not claims:
            return Faithfulness(None, 0, 0, self.name)
        joined = " ".join(context)
        bad = [c for c in claims if (support_of(c, joined) or 0.0) < CLAIM_SUPPORTED]
        return Faithfulness(
            (len(claims) - len(bad)) / len(claims), len(claims), len(claims) - len(bad),
            self.name, tuple(bad),
        )  # fmt: skip

    async def relevancy(self, question: str, answer: str) -> Relevancy:
        text = strip_markers(answer)
        q, a = await self._embedder.embed([question, text[:2000]])
        return Relevancy(cosine(q, a), self.name)


class LLMJudge:
    name = "llm"

    def __init__(self, llm: LLM, embedder: Embedder):
        self._llm = llm
        self._embedder = embedder
        self._lexical = LexicalJudge(embedder)
        self.fallbacks = 0

    async def faithfulness(self, answer: str, context: list[str]) -> Faithfulness:
        claims = claims_of(answer)
        if not claims:
            return Faithfulness(None, 0, 0, self.name)
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
        prompt = prompts.get("eval_faithfulness").render(
            context="\n\n".join(context)[:CONTEXT_CHARS], claims=listing
        )
        try:
            reply = await self._llm.complete(
                [ChatMessage("user", prompt)], temperature=0.0, max_tokens=60 + 25 * len(claims)
            )
            verdicts = _verdicts(reply.text)
        except ProviderError:
            verdicts = {}
        if len(verdicts) < len(claims):  # a missing or partial verdict list: do not guess
            self.fallbacks += 1
            lexical = await self._lexical.faithfulness(answer, context)
            return Faithfulness(
                lexical.score, lexical.claims, lexical.supported, "lexical (fallback)",
                lexical.unsupported,
            )  # fmt: skip
        bad = tuple(c for i, c in enumerate(claims, start=1) if verdicts[i] != "supported")
        return Faithfulness(
            (len(claims) - len(bad)) / len(claims), len(claims), len(claims) - len(bad),
            self.name, bad,
        )  # fmt: skip

    async def relevancy(self, question: str, answer: str) -> Relevancy:
        text = strip_markers(answer)
        try:
            reply = await self._llm.complete(
                [
                    ChatMessage(
                        "user",
                        prompts.get("eval_questions").render(
                            answer=text[:2000], count=str(QUESTIONS)
                        ),
                    )
                ],
                temperature=0.3,
                max_tokens=200,
            )
            asked = _questions(reply.text)
        except ProviderError:
            asked = []
        if not asked:
            self.fallbacks += 1
            lexical = await self._lexical.relevancy(question, answer)
            return Relevancy(lexical.score, "lexical (fallback)")
        vectors = await self._embedder.embed([question, *asked])
        scores = [cosine(vectors[0], v) for v in vectors[1:]]
        return Relevancy(sum(scores) / len(scores), self.name)


def _verdicts(text: str) -> dict[int, str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        rows = json.loads(match.group(0)).get("verdicts", [])
    except (ValueError, AttributeError):
        return {}
    out: dict[int, str] = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            verdict = str(row["verdict"]).lower()
            if verdict in ("supported", "unsupported", "contradicted"):
                out[int(row["id"])] = verdict
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _questions(text: str) -> list[str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return []
    try:
        rows: Any = json.loads(match.group(0)).get("questions", [])
    except (ValueError, AttributeError):
        return []
    found = (
        [" ".join(q.split()) for q in rows if isinstance(q, str)] if isinstance(rows, list) else []
    )
    return [q for q in found if 3 <= len(q) <= 300 and any(c.isalpha() for c in q)][:QUESTIONS]
