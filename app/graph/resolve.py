"""Entity resolution (Phase 5.6): deciding that "Kestrel Cloud", "Kestrel Cloud, Inc." and "KC"
are one thing, and that "Pro plan" and "Enterprise plan" are not.

Merging wrongly is worse than not merging (two different things become one node and every answer
about either is polluted), so the rules are conservative and explainable:

1. the *normalised* names are equal (case, accents, punctuation and corporate suffixes ignored);
2. an acronym matches the initials of a multi-word name ("WHO" and "World Health Organization");
3. the names are near-identical strings (one letter apart, a plural), and long enough that a one-
   letter difference is a typo rather than a different word.

Two entities only merge if their types are compatible (equal, or one of them is generic).
Everything merged is kept as an alias, so the original wording is never lost.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher

GENERIC = {"OTHER", "CONCEPT"}
_SUFFIXES = {
    "inc",
    "incorporated",
    "ltd",
    "limited",
    "llc",
    "corp",
    "corporation",
    "co",
    "company",
    "gmbh",
    "plc",
    "sa",
    "ag",
    "bv",
    "the",
}
FUZZY_MIN_LENGTH = 7
FUZZY_RATIO = 0.92


def normalize(name: str) -> str:
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    tokens = re.sub(r"[^0-9a-z]+", " ", text).split()
    while tokens and tokens[-1] in _SUFFIXES:
        tokens.pop()
    while tokens and tokens[0] == "the":
        tokens.pop(0)
    return " ".join(tokens)


def acronym(name: str) -> str | None:
    """The initials of a multi-word name ("World Health Organization" -> "who")."""
    words = [
        w
        for w in re.sub(r"[^0-9A-Za-z ]+", " ", name).split()
        if w.casefold() not in {"of", "the", "and", "for"}
    ]
    return "".join(w[0] for w in words).casefold() if len(words) >= 2 else None


def compatible(a: str, b: str) -> bool:
    return a == b or a in GENERIC or b in GENERIC


@dataclass
class Known:
    """What the index needs to know about an existing entity."""

    id: object
    name: str
    norm: str
    type: str
    aliases: list[str] = field(default_factory=list)


class EntityIndex:
    def __init__(self, entities: Iterable[Known] = ()):
        self._by_norm: dict[str, list[Known]] = {}
        self._by_acronym: dict[str, list[Known]] = {}
        self._all: list[Known] = []
        for entity in entities:
            self.add(entity)

    def add(self, entity: Known) -> None:
        self._all.append(entity)
        for name in {entity.name, *entity.aliases}:
            self._by_norm.setdefault(normalize(name), []).append(entity)
        if (initials := acronym(entity.name)) is not None:
            self._by_acronym.setdefault(initials, []).append(entity)

    def match(self, name: str, kind: str) -> Known | None:
        """The existing entity `name` should merge into, or None if it is new."""
        norm = normalize(name)
        if not norm:
            return None
        for entity in self._by_norm.get(norm, []):
            if compatible(entity.type, kind):
                return entity
        compact = name.replace(".", "").strip()
        if compact.isupper() and 2 <= len(compact) <= 6 and " " not in compact:
            for entity in self._by_acronym.get(compact.casefold(), []):
                if compatible(entity.type, kind):
                    return entity
        if (initials := acronym(name)) is not None:
            for entity in self._by_norm.get(initials, []):
                if compatible(entity.type, kind) and len(entity.norm) <= 6:
                    return entity
        if len(norm) >= FUZZY_MIN_LENGTH:
            best: tuple[float, Known] | None = None
            for entity in self._all:
                if not compatible(entity.type, kind) or abs(len(entity.norm) - len(norm)) > 2:
                    continue
                ratio = SequenceMatcher(None, norm, entity.norm).ratio()
                if ratio >= FUZZY_RATIO and (best is None or ratio > best[0]):
                    best = (ratio, entity)
            if best:
                return best[1]
        return None
