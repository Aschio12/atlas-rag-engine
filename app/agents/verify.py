"""Verifying an answer against its sources (Phase 5.4, Self-RAG style).

After an answer is written, each of its claims is checked against the sources it cites: supported,
unsupported (not in the sources, even if true) or contradicted (the sources say otherwise). A
model judges, strictly about numbers, names and conditions; without one, the lexical support
score from `citations` stands in. Sentences that carry no citation at all are unsupported by
definition.

What happens with the verdicts is the caller's choice: the agent regenerates the answer once with
the problem claims listed, then flags whatever is still unsupported instead of hiding it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from app.generate import prompts
from app.generate.citations import SUPPORT_MIN, Grounding
from app.providers.base import LLM, ChatMessage
from app.providers.errors import ProviderError
from app.retrieve.types import ContextBlock

Verdict = Literal["supported", "unsupported", "contradicted"]
SOURCE_CHARS = 700
MAX_CLAIMS = 20


@dataclass(frozen=True)
class ClaimCheck:
    text: str
    labels: list[str]
    verdict: Verdict
    reason: str
    method: Literal["model", "lexical", "uncited"]


@dataclass
class Verification:
    checks: list[ClaimCheck] = field(default_factory=list)
    model_calls: int = 0

    @property
    def problems(self) -> list[ClaimCheck]:
        return [c for c in self.checks if c.verdict != "supported"]

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def supported_share(self) -> float | None:
        return (
            None
            if not self.checks
            else sum(c.verdict == "supported" for c in self.checks) / len(self.checks)
        )

    def feedback(self) -> str:
        """What to tell the model when asking it to fix its answer."""
        lines = []
        for c in self.problems:
            what = (
                "contradicts the sources"
                if c.verdict == "contradicted"
                else "is not in the sources"
            )
            lines.append(f'- "{c.text}" {what}.')
        return "\n".join(lines)


def _lexical(text: str, labels: list[str], support: dict[str, float | None]) -> ClaimCheck:
    best = max((v for v in support.values() if v is not None), default=None)
    if best is None or best >= SUPPORT_MIN:
        return ClaimCheck(
            text, labels, "supported", "its words appear in the cited source", "lexical"
        )
    return ClaimCheck(
        text, labels, "unsupported", "the cited source does not mention it", "lexical"
    )


def _parse(text: str) -> dict[int, tuple[Verdict, str]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        rows = json.loads(match.group(0)).get("verdicts", [])
    except (ValueError, AttributeError):
        return {}
    out: dict[int, tuple[Verdict, str]] = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            verdict = str(row["verdict"]).strip().lower()
            if verdict in ("supported", "unsupported", "contradicted"):
                out[int(row["id"])] = (verdict, str(row.get("reason", ""))[:200])  # type: ignore[assignment]
        except (KeyError, TypeError, ValueError):
            continue
    return out


async def verify_answer(
    llm: LLM | None, grounding: Grounding, blocks: list[ContextBlock]
) -> Verification:
    by_label = {b.label: b for b in blocks}
    result = Verification()
    claims = grounding.claims[:MAX_CLAIMS]
    verdicts: dict[int, tuple[Verdict, str]] = {}
    if llm is not None and claims:
        rendered = []
        for i, claim in enumerate(claims, 1):
            sources = "\n".join(
                f'<source id="{label}">'
                f"{' '.join(by_label[label].text.split())[:SOURCE_CHARS]}</source>"
                for label in claim.labels
                if label in by_label
            )
            rendered.append(f'Claim {i}: "{claim.text}"\nCites:\n{sources}')
        prompt = prompts.get("verify").render(claims="\n\n".join(rendered))
        try:
            response = await llm.complete(
                [ChatMessage("user", prompt)], temperature=0.0, max_tokens=80 + 60 * len(claims)
            )
            result.model_calls = 1
            verdicts = _parse(response.text)
        except ProviderError:
            verdicts = {}
    for i, claim in enumerate(claims, 1):
        if i in verdicts:
            verdict, reason = verdicts[i]
            result.checks.append(
                ClaimCheck(claim.text, claim.labels, verdict, reason or verdict, "model")
            )
        else:
            result.checks.append(_lexical(claim.text, claim.labels, claim.support))
    for sentence in grounding.uncited:
        result.checks.append(
            ClaimCheck(sentence, [], "unsupported", "it cites no source", "uncited")
        )
    return result
