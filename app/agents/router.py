"""The router (Phase 5.1): the cheapest strategy that can answer a question.

Most questions are lookups and need one retrieval and one answer. Spending an agent loop on
"hello", or a single search on "compare the Free and Pro plans and count the differences", wastes
money or answers badly. The router classifies the question and maps it to a strategy:

    chitchat      -> direct   a short reply, no retrieval
    lookup        -> simple   retrieve once and answer (the Phase 4 pipeline)
    multi_hop     -> agent    plan, retrieve, grade, answer, verify
    comparison    -> agent
    aggregation   -> agent    (tables and calculations: sql_query, calculator)
    out_of_scope  -> refuse   a polite pointer to what the assistant is for

Two tiers keep it cheap: rules catch the obvious (greetings), a model classifies the rest, and when
the model is unavailable or unsure, keyword cues give a sensible answer instead of an error.
Refusing is the costly mistake (a legitimate question turned away), so `out_of_scope` from a model
is accepted only with high confidence; otherwise the question is treated as a lookup and the
answering pipeline's own abstention ("I couldn't find this") handles an absent answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from app.generate import prompts
from app.providers.base import LLM, ChatMessage
from app.providers.errors import ProviderError


class Route(StrEnum):
    CHITCHAT = "chitchat"
    LOOKUP = "lookup"
    MULTI_HOP = "multi_hop"
    COMPARISON = "comparison"
    AGGREGATION = "aggregation"
    OUT_OF_SCOPE = "out_of_scope"


class Strategy(StrEnum):
    DIRECT = "direct"
    SIMPLE = "simple"
    AGENT = "agent"
    REFUSE = "refuse"


STRATEGY = {
    Route.CHITCHAT: Strategy.DIRECT,
    Route.LOOKUP: Strategy.SIMPLE,
    Route.MULTI_HOP: Strategy.AGENT,
    Route.COMPARISON: Strategy.AGENT,
    Route.AGGREGATION: Strategy.AGENT,
    Route.OUT_OF_SCOPE: Strategy.REFUSE,
}
OUT_OF_SCOPE_MIN_CONFIDENCE = 0.8
LLM_MIN_CONFIDENCE = 0.5  # below this the keyword cues decide instead
MAX_SUB_QUESTIONS = 4
MAX_HISTORY_CHARS = 1200


@dataclass
class RouteDecision:
    route: Route
    confidence: float
    reason: str
    source: Literal["rules", "model", "cues"]
    sub_questions: list[str] = field(default_factory=list)

    @property
    def strategy(self) -> Strategy:
        return STRATEGY[self.route]


# ---- rules ------------------------------------------------------------------------------------

_GREETING = re.compile(
    r"^(hi|hello|hey|hiya|howdy|good (morning|afternoon|evening)|greetings|yo)\b[\s!.,?]*"
    r"(there|atlas|everyone|team)?[\s!.,?]*$",
    re.IGNORECASE,
)
_THANKS = re.compile(
    r"^(thanks|thank you|thx|ty|cheers|much appreciated)( (so much|a lot|very much))?"
    r"( atlas)?[\s!.,]*$",
    re.IGNORECASE,
)
_BYE = re.compile(
    r"^(bye|goodbye|see you|see ya|good night|cya)( (later|soon))?[\s!.,]*$", re.IGNORECASE
)
_HOW_ARE_YOU = re.compile(
    r"^how are you( doing| today)?[\s?!.]*$|^what'?s up[\s?!.]*$", re.IGNORECASE
)
_WHO_ARE_YOU = re.compile(r"^(who|what) are you[\s?!.]*$|^what can you do[\s?!.]*$", re.IGNORECASE)

REPLIES = {
    "greeting": "Hello! I'm Atlas. Ask me anything about the documents in this workspace.",
    "thanks": "You're welcome! Ask me if there is anything else in your documents.",
    "bye": "Goodbye! Come back whenever you have a question about your documents.",
    "how_are_you": "I'm doing well, thanks! What would you like to know about your documents?",
    "who_are_you": (
        "I'm Atlas. I answer questions using only the documents in this workspace, and I "
        "show where each answer comes from."
    ),
}


def template_reply(question: str) -> str | None:
    """A canned reply for the small talk the rules recognise, else None."""
    text = question.strip()
    for key, pattern in (
        ("greeting", _GREETING),
        ("thanks", _THANKS),
        ("bye", _BYE),
        ("how_are_you", _HOW_ARE_YOU),
        ("who_are_you", _WHO_ARE_YOU),
    ):
        if pattern.match(text):
            return REPLIES[key]
    return None


def quick_route(question: str) -> RouteDecision | None:
    if template_reply(question) is not None:
        return RouteDecision(Route.CHITCHAT, 0.99, "small talk", "rules")
    return None


# ---- keyword cues -----------------------------------------------------------------------------

_COMPARISON = re.compile(
    r"\b(compare|comparison|versus|vs\.?|differ(?:s|ence|ences|ent)?|difference between|"
    r"better than|similarities|pros and cons)\b",
    re.IGNORECASE,
)
_AGGREGATION = re.compile(
    r"\b(how many|how much (?:in total|in all)|count|total|sum of|average|mean|median|maximum|"
    r"minimum|highest|lowest|largest|smallest|most|least|list (?:all|every)|every|across all|"
    r"percentage|percent of|per (?:region|month|year|product|customer))\b",
    re.IGNORECASE,
)
_MULTI_HOP = re.compile(
    r"\b(and then|after that|who (?:manages|owns|leads|wrote|founded)\b.*\b(?:that|which)|"
    r"of the .+ (?:that|which|who)|whose|the (?:author|owner|manager|founder) of)\b",
    re.IGNORECASE,
)


def split_sub_questions(question: str) -> list[str]:
    """Pieces of a compound question: "A? and B?" or "compare X and Y" become searchable parts."""
    text = question.strip()
    parts = [p.strip() for p in re.split(r"\?\s+(?=\S)", text) if p.strip()]
    if len(parts) > 1:
        return [p if p.endswith("?") else p + "?" for p in parts][:MAX_SUB_QUESTIONS]
    match = re.search(
        r"\b(?:compare|difference between|differences between|contrast)\s+(.+?)\s+"
        r"(?:and|with|to|vs\.?|versus)\s+(.+?)[\s?.!]*$",
        text,
        re.IGNORECASE,
    )
    if match:
        return [match.group(1).strip(), match.group(2).strip()][:MAX_SUB_QUESTIONS]
    return []


def heuristic_route(question: str) -> RouteDecision:
    """A classification from keyword cues alone: never fails, and rarely sends a real question
    anywhere worse than the standard pipeline."""
    text = question.strip()
    if _COMPARISON.search(text):
        return RouteDecision(
            Route.COMPARISON, 0.6, "wording asks to compare", "cues", split_sub_questions(text)
        )
    if _AGGREGATION.search(text):
        return RouteDecision(Route.AGGREGATION, 0.55, "wording asks for a count or total", "cues")
    subs = split_sub_questions(text)
    if len(subs) > 1 or _MULTI_HOP.search(text):
        return RouteDecision(Route.MULTI_HOP, 0.5, "the question has several parts", "cues", subs)
    return RouteDecision(Route.LOOKUP, 0.6, "a single question", "cues")


# ---- the model --------------------------------------------------------------------------------


def _parse(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _from_model(data: dict | None) -> RouteDecision | None:
    if not data:
        return None
    try:
        route = Route(str(data.get("route", "")).strip().lower())
    except ValueError:
        return None
    try:
        confidence = min(max(float(data.get("confidence", 0.7)), 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.7
    subs = [
        " ".join(s.split())
        for s in (data.get("sub_questions") or [])
        if isinstance(s, str) and len(s.split()) >= 2
    ][:MAX_SUB_QUESTIONS]
    reason = str(data.get("reason", ""))[:200] or "classified by the model"
    return RouteDecision(route, confidence, reason, "model", subs)


async def route_question(
    llm: LLM | None,
    question: str,
    *,
    history: list[tuple[str, str]] | None = None,
    collections: list[tuple[str, str]] | None = None,
) -> RouteDecision:
    """Classify `question`. `history` is (role, text) pairs, `collections` (name, description)."""
    if (quick := quick_route(question)) is not None:
        return quick
    fallback = heuristic_route(question)
    if llm is None:
        return fallback
    lines = [f"- {name}: {desc or 'no description'}" for name, desc in (collections or [])]
    recent = "\n".join(f"{role}: {text}" for role, text in (history or [])[-4:])
    prompt = prompts.get("route").render(
        collections="\n".join(lines) or "(none)",
        history=recent[-MAX_HISTORY_CHARS:] or "(none)",
        question=question,
    )
    try:
        response = await llm.complete(
            [ChatMessage("user", prompt)], temperature=0.0, max_tokens=300
        )
    except ProviderError:
        return fallback
    decision = _from_model(_parse(response.text))
    if decision is None or decision.confidence < LLM_MIN_CONFIDENCE:
        return fallback
    if decision.route is Route.OUT_OF_SCOPE and decision.confidence < OUT_OF_SCOPE_MIN_CONFIDENCE:
        return RouteDecision(
            Route.LOOKUP, decision.confidence, "possibly off-topic; searching to be sure", "model"
        )
    if decision.route in (Route.MULTI_HOP, Route.COMPARISON) and not decision.sub_questions:
        decision.sub_questions = fallback.sub_questions
    return decision
