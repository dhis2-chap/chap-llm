"""Output check, signal step "place_and_period": the place and the period in the facts, and no other.

The reply must name both. Any other month, week or year is rejected, also a correct one that
is not in the facts (the last month with data, the months C-SUM looks at). The period may be
written as in the facts, or as "August 2010" or "week 3 of 2024". A month without a year must
be the forecast's month ("cases in August in past years").

A place: every capitalised word inside a sentence must be in the facts, or be a month or an
abbreviation. This is stricter than the shared "names" step, which reads names with a language
model that does not see all of them. That step still covers a name at the start of a sentence.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, Optional

from chap_llm.check.parse import Explanation, text_fields
from chap_llm.check.signal.text import Facts, Sentence, name_pattern, sentences

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"]
_NUMBERS = {name: i for i, full in enumerate(_MONTHS, start=1) for name in (full, full[:3])} | {"sept": 9}
_NAMES = sorted(_NUMBERS, key=len, reverse=True)
_YEAR = r"(?:19|20)\d\d"

_CODE = re.compile(rf"\b({_YEAR})-(?:([WS])(\d{{1,2}})|(\d{{2}}))\b(?:-\d\d\b)?", re.IGNORECASE)
_WEEK = re.compile(rf"\bweek\s+(?:number\s+)?(\d{{1,2}})\b(?:(?:\s+(?:of|in)|,)?\s+({_YEAR})\b)?"
                   rf"|\b(\d{{1,2}})(?:st|nd|rd|th)\s+week\b(?:\s+(?:of|in)\s+({_YEAR})\b)?", re.IGNORECASE)
_MONTH_YEAR = re.compile(rf"\b({'|'.join(_NAMES)})\b(?:\s+of|,)?\s+({_YEAR})\b", re.IGNORECASE)
# without a year only with a capital: "may" and "march" are also ordinary words
_MONTH = re.compile(rf"\b({'|'.join(n.capitalize() for n in _NAMES)})\b")
_BARE_YEAR = re.compile(rf"\b{_YEAR}s?\b")
_RELATIVE = re.compile(r"\b(next|last|previous)\s+(month|week)\b", re.IGNORECASE)
_SEASON = re.compile(r"\b(?:summer|winter|autumn|spring|(?:rainy|dry|wet) season)\b|\b(?:early|mid|late)[- ]DATE\b", re.IGNORECASE)
_PART_OF_PLACE = re.compile(r"\b(?:north|south|east|west|centr)\w*\b(?:[- ]\w+)? (?:part|half|PLACE|districts?|areas?)\b", re.IGNORECASE)
_ORDINAL = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)\b(?![\s-]+percentile)", re.IGNORECASE)

Date = tuple[Optional[int], Optional[str], Optional[int]]  # year, "month" or "week", number


def dates(text: str) -> tuple[set[Date], str]:
    """Every date in the text, and the text without them."""
    found: set[Date] = set()

    def take(pattern: re.Pattern[str], read) -> None:
        nonlocal text
        found.update(read(m) for m in pattern.finditer(text))
        text = pattern.sub("DATE", text)

    take(_CODE, lambda m: (int(m[1]), "week" if m[2] else "month", int(m[3] or m[4])))
    take(_WEEK, lambda m: (int(m[2] or m[4]) if m[2] or m[4] else None, "week", int(m[1] or m[3])))
    take(_MONTH_YEAR, lambda m: (int(m[2]), "month", _NUMBERS[m[1].lower()]))
    take(_MONTH, lambda m: (None, "month", _NUMBERS[m[1].lower()]))
    take(_BARE_YEAR, lambda m: (int(m[0]) if m[0].isdigit() else 0, None, None))  # "2010s" is never right
    return found, text


def sentences_without_dates(explanation: Explanation, facts: Facts) -> Iterator[Sentence]:
    """``sentences``, with every date as the word DATE. For the steps that look for words such as
    "may": in "the forecast for May 2010 raised a signal" it is no word of doubt."""
    for sentence in sentences(explanation, facts):
        yield Sentence(sentence.where, dates(sentence.text)[1], dates(sentence.before)[1])


# Capitalised inside a sentence without being a name.
_NOT_NAMES = {"date", "place", "model", "chap", "who", "dhis"}
_CAPITALISED = re.compile(r"(?<![\w-])[^\W\d_a-z][^\W\d_]+")
_STARTS_SENTENCE = re.compile(r"(?:^|[.!?:;\"'(\[“]\s*)$")


def check_place_and_period(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    signal = Facts.read(facts)
    period, horizon, place = (facts["forecast"][key] for key in ("period", "horizon", "location"))
    (year, unit, number), = dates(period)[0]
    # "the Simple Multistep model" for the name simple_multistep_model
    names = [facts["model"].get("name"), (facts["chance"] or {}).get("level"), *(e["name"] for e in facts.get("levels") or [])]
    known = _NOT_NAMES | {w.lower() for name in names for w in re.findall(r"[^\W\d_]+", name or "")}
    problems: list[str] = []
    named = False
    for sentence in sentences(explanation, signal):
        found, rest = dates(sentence.text)
        named = named or (year, unit, number) in found
        if any(y not in (year, None) or (u, n) not in ((unit, number), (None, None)) for y, u, n in found):
            problems.append(f"{sentence.where}: a month, week or year is not the period in the facts.")
        # "next month" is one period ahead; "last month" is never the period of a forecast
        if _SEASON.search(rest) or any(m[1].lower() != "next" or horizon != 1 or m[2].lower() != unit for m in _RELATIVE.finditer(rest)):
            problems.append(f"{sentence.where}: a season or a period relative to now does not match the facts.")
        if _PART_OF_PLACE.search(rest):
            problems.append(f"{sentence.where}: a part of the place is named; the facts have only the place.")
        if _ORDINAL.search(rest):
            problems.append(f"{sentence.where}: a day or an ordinal number is not in the facts.")
        if any(m.group().lower() not in known and not m.group().startswith("LEVELX")
               and not _STARTS_SENTENCE.search(rest[:m.start()]) for m in _CAPITALISED.finditer(rest)):
            problems.append(f"{sentence.where}: a capitalised word is not in the facts; it may be another place.")
    if not named:
        problems.append("The reply does not name the period in the facts.")
    if not any(name_pattern(place).search(text) for _, text in text_fields(explanation)):
        problems.append("The reply does not name the place in the facts.")
    return list(dict.fromkeys(problems))
