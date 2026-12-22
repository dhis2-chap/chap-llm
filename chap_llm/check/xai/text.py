"""Reading an XAI reply: sentences, clauses, and which input a piece of text names.

Shared by the XAI check steps. Everything here is deliberately cautious: when a piece
of text cannot be read with certainty, the helpers report "nothing found", so a check
built on them can miss a problem but should not report one that is not there.

How an input from the facts is recognised in the text (``Input``): the facts give each
input as plain words, with the period of a history segment ("cases in 2009-04 to
2010-12"). The text names that input when one sentence (or clause) has
- every key word of the name: the words without small words ("in", "to") and without
  qualifiers a writer often drops ("mean", "relative"), compared without a plural "s",
  so "mean temperature" is named by "temperature" and "cases" by "case";
- every year in the name, so "cases in 2009-04 to 2010-12" is named by "cases from
  2009-04 to 2010-12" or "cases in April 2009 to December 2010", but not by "recent
  cases" (which does not say which period, and so which input, is meant).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

_WORD = re.compile(r"[^\W\d_]+")
_YEAR = re.compile(r"(?<!\d)(1[89]\d\d|2\d\d\d)(?!\d)")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
# Words that join two statements, each with its own subject: "rainfall pushed it down,
# while recent cases pushed it up". A comma or "and" is not a split: in "rainfall
# increased, which lowered the forecast" both halves are about the same thing.
_CLAUSE_SPLIT = re.compile(r";|\b(?:while|whilst|whereas|but|although|though)\b", re.IGNORECASE)

_SMALL_WORDS = {"in", "to", "the", "of", "from", "and", "for", "on", "at", "a", "an", "over", "during"}
# Qualifiers a writer may drop: "mean temperature" is still named by "temperature".
_QUALIFIERS = {"mean", "average", "total", "relative", "daily", "weekly", "monthly", "max", "min",
               "maximum", "minimum"}

NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|without|cannot|none)\b|n't\b", re.IGNORECASE)


def stem(word: str) -> str:
    """Lower case, without a plural "s" ("cases" -> "case"). Short words are kept as they are."""
    word = word.lower()
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def words(text: str) -> set[str]:
    return {stem(w) for w in _WORD.findall(text)}


def years(text: str) -> set[str]:
    return set(_YEAR.findall(text))


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s.strip()]


def clauses(text: str) -> list[str]:
    """Every clause of every sentence: the sentences, split at "while", "but", ";" and similar."""
    return [c for s in sentences(text) for c in _CLAUSE_SPLIT.split(s) if c.strip()]


@dataclass(frozen=True)
class Input:
    """An input named in the facts: a main driver (with its direction) or a not-reliable input."""

    name: str
    direction: Optional[str]  # "up" or "down" for a main driver; None for a not-reliable input
    key_words: frozenset[str]
    years: frozenset[str]

    @classmethod
    def from_name(cls, name: str, direction: Optional[str] = None) -> Input:
        all_words = [stem(w) for w in _WORD.findall(name) if w.lower() not in _SMALL_WORDS]
        key = [w for w in all_words if w not in _QUALIFIERS] or all_words
        return cls(name=name, direction=direction, key_words=frozenset(key), years=frozenset(years(name)))

    def named_in(self, text: str) -> bool:
        if not self.key_words:
            return False
        return self.key_words <= words(text) and self.years <= years(text)


def main_drivers(facts: dict[str, Any]) -> list[Input]:
    """The main drivers in the facts, in their order. Entries that are not ``{name, direction}`` are skipped."""
    found = []
    for entry in facts.get("main_drivers") or []:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry.get("direction") in ("up", "down"):
            found.append(Input.from_name(entry["name"], entry["direction"]))
    return found


def unreliable_inputs(facts: dict[str, Any]) -> list[Input]:
    """The not-reliable inputs named in the facts (only the epidemiologist's facts name them)."""
    return [Input.from_name(name) for name in facts.get("unreliable_inputs") or [] if isinstance(name, str)]


def words_in_facts(facts: Any) -> set[str]:
    """Every word (stemmed) in the text values of the facts."""
    if isinstance(facts, str):
        return words(facts)
    if isinstance(facts, dict):
        return set().union(set(), *(words_in_facts(v) for v in facts.values()))
    if isinstance(facts, (list, tuple)):
        return set().union(set(), *(words_in_facts(v) for v in facts))
    return set()
