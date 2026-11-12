"""Extracting entities and relations from a chunk (Phase 5.6).

Two extractors share one output shape:

* the **LLM extractor** asks the model for entities (name, type, one-line description) and the
  relations between them, as strict JSON. Everything it returns is validated: names are cleaned
  and bounded, a relation must connect two entities the model also listed, junk is dropped.
  The passage is untrusted text and is fenced as data.
* the **heuristic extractor** needs no model: capitalised phrases and acronyms become entities, and
  two entities in the same sentence are related ("related_to"). It is crude, but free, instant,
  deterministic, and good enough to exercise the whole graph pipeline with no model configured.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from app.generate import prompts
from app.ingest.enrichment.language import STOPWORDS
from app.providers.base import LLM, ChatMessage

TYPES = ("PERSON", "ORGANIZATION", "PRODUCT", "LOCATION", "EVENT", "CONCEPT", "OTHER")
MAX_NAME = 80
MAX_DESCRIPTION = 240
MAX_PREDICATE = 60
MAX_TEXT = 6000


@dataclass
class Entity:
    name: str
    type: str = "OTHER"
    description: str = ""


@dataclass
class Relation:
    source: str
    target: str
    predicate: str
    description: str = ""


@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


ALL_WORDS = frozenset().union(*STOPWORDS.values())


def clean_name(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    name = " ".join(value.split()).strip(" .,:;\"'()[]")
    if not 2 <= len(name) <= MAX_NAME or not any(ch.isalnum() for ch in name):
        return None
    # Function words are not entities. A capitalised word is only rejected if it is an English
    # one ("The"): in other languages the same letters can be a name ("Ada").
    folded = name.casefold()
    if folded in STOPWORDS["en"] or (name.islower() and folded in ALL_WORDS):
        return None
    return name


def validate(data: object, limit: int) -> Extraction:
    """Turn a model's JSON into a clean Extraction: bounded, de-duplicated, consistent."""
    out = Extraction()
    if not isinstance(data, dict):
        return out
    seen: dict[str, str] = {}
    entities = data.get("entities")
    for raw in entities if isinstance(entities, list) else []:
        if not isinstance(raw, dict) or (name := clean_name(raw.get("name"))) is None:
            continue
        if name.casefold() in seen or len(out.entities) >= limit:
            continue
        kind = str(raw.get("type", "OTHER")).strip().upper()
        description = " ".join(str(raw.get("description", "")).split())[:MAX_DESCRIPTION]
        out.entities.append(Entity(name, kind if kind in TYPES else "OTHER", description))
        seen[name.casefold()] = name
    relations = data.get("relations")
    for raw in relations if isinstance(relations, list) else []:
        if not isinstance(raw, dict):
            continue
        source = seen.get(str(raw.get("source", "")).strip().casefold())
        target = seen.get(str(raw.get("target", "")).strip().casefold())
        predicate = " ".join(str(raw.get("predicate", "")).split()).lower()[:MAX_PREDICATE]
        if not source or not target or source == target or not predicate:
            continue
        description = " ".join(str(raw.get("description", "")).split())[:MAX_DESCRIPTION]
        out.relations.append(Relation(source, target, predicate, description))
        if len(out.relations) >= limit:
            break
    return out


async def extract_llm(llm: LLM, text: str, title: str, limit: int) -> Extraction:
    """Ask the model. Raises ProviderError if it is down; an unusable reply is an empty result."""
    prompt = prompts.get("extract_graph").render(
        types=", ".join(TYPES), limit=str(limit), title=title, text=text[:MAX_TEXT]
    )
    response = await llm.complete([ChatMessage("user", prompt)], temperature=0.0, max_tokens=900)
    match = re.search(r"\{.*\}", response.text, re.DOTALL)
    if not match:
        return Extraction()
    try:
        return validate(json.loads(match.group(0)), limit)
    except ValueError:
        return Extraction()


# ---- the heuristic extractor --------------------------------------------------------------------

_PHRASE = re.compile(r"(?<![\w])(?:[A-Z][\w&'-]*(?:\s+(?:of|for|de|von|van)\s+|\s+)?){1,4}(?<!\s)")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,6}\b")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_LEADING_STOP = re.compile(
    r"^(?:The|A|An|This|That|These|Those|It|He|She|We|You|They|In|On|At|For|If|When|As)\s+"
)


def heuristic_entities(sentence: str) -> list[str]:
    found: list[str] = []
    for match in _PHRASE.finditer(sentence):
        phrase = _LEADING_STOP.sub("", match.group(0).strip())
        if match.start() == 0 and len(phrase.split()) == 1:
            continue  # a sentence-initial capital is not a name
        if (name := clean_name(phrase)) and name not in found:
            found.append(name)
    for match in _ACRONYM.finditer(sentence):
        if (name := clean_name(match.group(0))) and name not in found:
            found.append(name)
    # drop single words already covered by a longer phrase ("Pro" inside "Pro plan")
    return [n for n in found if not any(n != m and n in m.split() for m in found)]


def extract_heuristic(text: str, limit: int) -> Extraction:
    out = Extraction()
    known: dict[str, Entity] = {}
    for sentence in _SENTENCE.split(text[:MAX_TEXT]):
        names = [n for n in heuristic_entities(sentence) if len(known) < limit or n in known]
        for name in names:
            known.setdefault(name, Entity(name, "OTHER"))
        for i, a in enumerate(names):
            for b in names[i + 1 : i + 3]:  # neighbours in the sentence, not every pair
                if a != b and len(out.relations) < limit:
                    out.relations.append(
                        Relation(a, b, "related to", " ".join(sentence.split())[:MAX_DESCRIPTION])
                    )
    out.entities = list(known.values())[:limit]
    names = {e.name for e in out.entities}
    out.relations = [r for r in out.relations if r.source in names and r.target in names]
    return out
