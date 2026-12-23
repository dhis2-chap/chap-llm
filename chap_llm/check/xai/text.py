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
- every period in the name, with its month (or week): "cases in 2009-04 to 2010-12"
  is named by "cases from 2009-04 to 2010-12" or "cases in April 2009 to December
  2010", but not by "cases in 2009-07 to 2010-12" (another segment) or by "recent
  cases" (which does not say which period, and so which input, is meant);
- every ordinal in the name ("2nd"); a name without one is not named by words that
  follow an ordinal, so "cases, most recent period" is not named by "cases, 2nd most
  recent period".

A qualifier is only dropped when no other input in the facts has the same remaining
words: with both "maximum temperature" and "minimum temperature" in the facts, each
needs its qualifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

_WORD = re.compile(r"[^\W\d_]+")
_YEAR = re.compile(r"(?<!\d)(1[89]\d\d|2\d\d\d)(?!\d)")
# A chap period: a year, a year and month ("2009-04") or a year and week ("2024-W03").
_PERIOD = re.compile(r"(?<![\d-])(?:1[89]\d\d|2\d\d\d)(?:-(?:W\d{1,2}|\d{2}))?(?![\d-])")
_MONTHS = {name: i for i, names in enumerate([
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
    ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
    ("october", "oct"), ("november", "nov"), ("december", "dec")], start=1) for name in names}
_MONTH_YEAR = re.compile(r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?\s+(1[89]\d\d|2\d\d\d)\b",
                         re.IGNORECASE)
_ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
# an ordinal and the words after it: "2nd most recent period"
_ORDINAL_PHRASE = re.compile(r"\b\d+(?:st|nd|rd|th)\b(?:\W+[^\W\d_]+){1,3}", re.IGNORECASE)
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


def periods(text: str) -> set[str]:
    """The chap periods in a text, with "April 2009" read as "2009-04"."""
    text = _MONTH_YEAR.sub(lambda m: f"{m.group(2)}-{_MONTHS[m.group(1).lower()]:02d}", text)
    return set(_PERIOD.findall(text))


def ordinals(text: str) -> set[str]:
    return {o.lower() for o in _ORDINAL.findall(text)}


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
    periods: frozenset[str]
    ordinals: frozenset[str]

    @classmethod
    def from_name(cls, name: str, direction: Optional[str] = None, others: tuple[str, ...] = ()) -> Input:
        """``others``: the other input names in the facts; a qualifier is kept when dropping
        it would make this name look like one of them."""
        key = _key_words(name)
        if any(_key_words(other) == key and _all_words(other) != _all_words(name) for other in others):
            key = _all_words(name)
        return cls(name=name, direction=direction, key_words=key, periods=frozenset(periods(name)),
                   ordinals=frozenset(ordinals(name)))

    def named_in(self, text: str) -> bool:
        if not self.key_words:
            return False
        if not self.ordinals:
            text = _ORDINAL_PHRASE.sub(" ", text)  # "2nd most recent period" is another input
        return self.key_words <= words(text) and self.periods <= periods(text) and self.ordinals <= ordinals(text)


def _all_words(name: str) -> frozenset[str]:
    return frozenset(stem(w) for w in _WORD.findall(name) if w.lower() not in _SMALL_WORDS)


def _key_words(name: str) -> frozenset[str]:
    all_words = _all_words(name)
    return frozenset(w for w in all_words if w not in _QUALIFIERS) or all_words


def _names(facts: dict[str, Any]) -> tuple[str, ...]:
    entries = [e.get("name") for e in facts.get("main_drivers") or [] if isinstance(e, dict)]
    entries += list(facts.get("unreliable_features") or [])
    return tuple(name for name in entries if isinstance(name, str))


def main_drivers(facts: dict[str, Any]) -> list[Input]:
    """The main drivers in the facts, in their order. Entries that are not ``{name, direction}`` are skipped."""
    names = _names(facts)
    found = []
    for entry in facts.get("main_drivers") or []:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry.get("direction") in ("up", "down"):
            found.append(Input.from_name(entry["name"], entry["direction"], names))
    return found


def unreliable_features(facts: dict[str, Any]) -> list[Input]:
    """The not-reliable inputs named in the facts (only the epidemiologist's facts name them)."""
    names = _names(facts)
    return [Input.from_name(name, None, names) for name in facts.get("unreliable_features") or [] if isinstance(name, str)]


def words_in_facts(facts: Any) -> set[str]:
    """Every word (stemmed) in the text values of the facts."""
    if isinstance(facts, str):
        return words(facts)
    if isinstance(facts, dict):
        return set().union(set(), *(words_in_facts(v) for v in facts.values()))
    if isinstance(facts, (list, tuple)):
        return set().union(set(), *(words_in_facts(v) for v in facts))
    return set()
