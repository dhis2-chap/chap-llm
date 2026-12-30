"""Reading a signal reply: the text in one spelling, its sentences, and negation.

Shared by the signal check steps. Before any step reads the text:
- "53 percent" and "53 %" become "53%", and number words become digits ("two years");
- the place, the model and the levels of the signal policy are replaced by one word each
  (``PLACE``, ``MODEL``, ``LEVELXA``), so a digit in a name is not read as a number.

A level may be called "outbreak", "high" or "action". Such a name is replaced only where it is
used as a level ("the outbreak level", "at outbreak"): "an outbreak is certain" must stay as it
is for the other steps. In the same way a version "50" is replaced only next to the model.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Optional

from chap_llm.check.parse import Explanation, text_fields

LEVEL = re.compile(r"\bLEVELX[A-Z]\b")
_LEVEL_BESIDE = re.compile(r"^\s*\((?:(?:for|at)\s+)?(?:the\s+)?(LEVELX[A-Z])(?:\s+level)?\)")

# Where one statement ends and the next begins. A negation counts only inside its own statement.
BOUNDARY = re.compile(
    r"[,;:()–—]|\s-\s|\b(?:and|but|so|because|since|although|though|while|whereas|therefore|which|where|yet|"
    r"as(?= (?:the|its) chance))\b",
    re.IGNORECASE,
)
NEGATION = re.compile(r"\b(?:no|not|never|none|nor|neither|without|cannot|fail(?:s|ed)?)\b|n't\b", re.IGNORECASE)
# These have a "no" or "not" but deny nothing.
_NO_DOUBT = re.compile(
    r"\b(?:(?:there (?:is|was) )?no (?:doubt|question)(?: that)?|without (?:a )?(?:doubt|question))\b", re.IGNORECASE)
_NOT_ONLY = re.compile(r"\bnot (?:only|just|surprisingly)\b", re.IGNORECASE)

_SMALL = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
          "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_VALUES = {w: i for i, w in enumerate(_SMALL)} | {w: 10 * i for i, w in enumerate(_TENS, start=2)} | {"hundred": 100}
_UNIT = r"(?:(?:past|previous|single|full)[- ])?(?:years?|months?|weeks?|periods?|standard|percent|per cent)\b"
# "the two are close": two things named before, not a number
_THE_TWO = re.compile(rf"\b(?:the|these|those) two\b(?![- ]{_UNIT})", re.IGNORECASE)
_NUMBER_WORD = re.compile(
    r"\b(?:(" + "|".join(_TENS) + r")(?:[- ](" + "|".join(_SMALL[1:10]) + r"))?"
    rf"|(one)(?=[- ]{_UNIT})"  # "one" is mostly not a number ("one forecast")
    r"|(?:(?:a|one) )?(" + "|".join([_SMALL[0], *_SMALL[2:], "hundred"]) + r"))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Level:
    """One level's numbers. ``reached``, ``percent`` and ``margin`` are None when it was not judged."""

    reached: Optional[bool]
    percent: Optional[float]
    needed: Optional[float]
    margin: Optional[str]


@dataclass(frozen=True)
class Facts:
    """What the steps read from the signal facts."""

    raised: Optional[bool]
    headline: Optional[Level]       # the level in ``chance``; None when not judged
    signal_level: Optional[str]     # the word for the level the signal carries
    levels: dict[str, Level]        # word -> level; only the levels these facts name
    every_level: bool               # whether ``levels`` is the whole policy (epidemiologist)
    level_not_judged: bool          # with a judged level: whether another one was not judged
    names: tuple[tuple[re.Pattern[str], str], ...]  # (how a name is written, what replaces it), in order

    @classmethod
    def read(cls, facts: dict[str, Any]) -> Facts:
        raised, chance = facts["signal"]["raised"], facts["chance"]
        headline = Level(raised, chance["percent"], chance["needed_percent"], chance["margin"]) if chance else None
        by_name = {e["name"]: Level(e["reached"], e["percent"], e["needed_percent"], e["margin"])
                   for e in facts.get("levels") or []}
        every_level = bool(by_name)
        if chance and chance.get("level") is not None:
            by_name.setdefault(chance["level"], headline)
        word = {name: f"LEVELX{chr(ord('A') + i)}" for i, name in enumerate(by_name)}
        names = [(name_pattern(facts["forecast"]["location"]), "PLACE"), *_model_patterns(facts.get("model") or {})]
        # longest first, so "action" does not break "action plus"
        for name in sorted(word, key=len, reverse=True):
            names += [(pattern, rf"\g<1>{word[name]}") for pattern in _level_patterns(name, list(word))]
        return cls(
            raised=raised, headline=headline, signal_level=word.get(facts["signal"]["level"]),
            levels={word[name]: level for name, level in by_name.items()}, every_level=every_level,
            level_not_judged="level_not_judged" in facts["caveats"],
            names=tuple(names),
        )


def _words(name: str) -> str:
    """A regex for a name as a reply may write it: "level 1" for "level_1"."""
    words = [re.escape(word) for word in re.findall(r"[^\W_]+", name)] or [re.escape(name)]
    return rf"(?<!\w){r'[\W_]+'.join(words)}(?!\w)"


def name_pattern(name: str) -> re.Pattern[str]:
    """A name as a reply may write it: "Vientiane prefecture" for "Vientiane[prefecture]"."""
    return re.compile(rf"{_words(name)}[\])]?", re.IGNORECASE)


def _model_patterns(model: dict[str, Any]) -> list[tuple[re.Pattern[str], str]]:
    name, version = str(model.get("name") or ""), model.get("version")
    patterns = []
    if re.search(r"[^\W\d_]", name) and re.search(r"[\W\d_]", name):  # not a plain word such as "outbreak"
        patterns.append((name_pattern(name), "MODEL"))
    elif name.isdigit():
        patterns.append((re.compile(rf"\bmodel {name}\b(?!\s*(?:%|per))", re.IGNORECASE), "MODEL"))
    if version:
        beside = rf"(?:{_words(name)}|MODEL|\bmodel)" if name else r"\bmodel"
        patterns.append((re.compile(
            rf"(?:{beside}[\s(,]*(?:version\s+|v\.?\s*)?|\bversion\s+){_words(str(version))}(?!\s*(?:%|per|years?|months?|weeks?))\)?",
            re.IGNORECASE), "MODEL"))
    return patterns


_LEVEL_VERDICT = r"(?:reached|missed|met|passed|judged|exceeded|crossed|activated|fulfilled)"


def _level_patterns(name: str, every_name: list[str]) -> list[re.Pattern[str]]:
    """The places where a name is a level. Group 1 is what stands before it."""
    words = _words(name)
    letters, digits = re.search(r"[^\W\d_]", name), re.search(r"\d", name)
    if letters and digits:  # "level_1", "P95": never an ordinary word
        return [re.compile(rf"(){words}", re.IGNORECASE)]
    pair = rf"(?:\s+(?:and|or|nor)\s+(?:the\s+)?(?:{'|'.join(map(_words, every_name))}))?"
    places = [
        rf"([\"'“‘(]){words}(?=[\"'”’)])",
        rf"(){words}(?={pair}[\s-]+(?:signal\s+)?(?:levels?|stages?)\b)",
        rf"(\blevels?\s+(?:reached\s+)?(?:(?:called|named|is|was)\s+)?){words}",
    ]
    if letters or digits:
        no_article = r"(?<!\ba )(?<!\ban )"
        places += [
            rf"(\b(?:at|on|for|reach(?:ed|es|ing)?|passed|met|meets|missed|exceeded|crossed|but not|neither|both|nor)\s+){words}"
            r"(?=\s*(?:[.,;:)]|$)|\s+(?:for|in|and|or|nor|but|with|was|is|were|did|needs?|while|the)\b)",
            rf"(){no_article}{words}(?={pair}\s+(?:was|is|were|has been|did)\b(?:\s+\w+){{0,3}}?\s+{_LEVEL_VERDICT}\b)",
            rf"(){no_article}{words}(?=\s*[:(]\s*\d|\s+(?:had|has|needs?|needed|asks? for|asked for|requires?|required|got|gave)\s+"
            r"(?:\w+\s+){0,4}?\d+(?:%|\s*per))",
        ]
        if name.lower() not in ("signal", "a", "an", "the", "no"):
            places.append(rf"(){words}(?=\s+signals?\b)")
    if "_" in name:
        places.append(rf"(\b){re.escape(name)}\b")
    return [re.compile(place, re.IGNORECASE) for place in places]


def _digits(match: re.Match[str]) -> str:
    tens, unit, one, small = match.groups()
    return str(_VALUES[(tens or one or small).lower()] + (_VALUES[unit.lower()] if unit else 0))


def one_spelling(text: str, facts: Facts) -> str:
    text = text.replace("’", "'").replace("‑", "-").replace("\u00a0", " ").replace("\u202f", " ")
    for pattern, replacement in facts.names:
        text = pattern.sub(replacement, text)
    text = _NOT_ONLY.sub("indeed", _NO_DOUBT.sub("surely", text))
    text = re.sub(r"\bvs\.?(?=\W)", "versus", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.", r"\1", text)
    text = _NUMBER_WORD.sub(_digits, _THE_TWO.sub("both", text))
    return re.sub(r"(?<=\d)[\s-]*(?:%|percent\b|per\s?cent\b)", "%", text, flags=re.IGNORECASE)


@dataclass(frozen=True)
class Sentence:
    where: str      # the field it is in
    text: str
    before: str     # the sentence before it in the same field, "" for the first


def sentences(explanation: Explanation, facts: Facts) -> Iterator[Sentence]:
    """Every sentence of the summary and the section bodies (the headings are fixed)."""
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        before = ""
        for part in re.split(r"(?<=[.!?;])\s+", one_spelling(text, facts)):
            yield Sentence(where, part, before)
            before = part


def says_what_the_chance_is_of(text: str, match: re.Match[str]) -> bool:
    """Whether "reaching" says what the chance is of ("a 43% chance of reaching the action level"),
    and not that the level was reached. "The chance of reaching it was met" does say that."""
    return (match.group().lower().startswith("reaching")
            and bool(re.search(r"\b(?:chance|probability|likelihood)\s+of\s+$", text[:match.start()], re.IGNORECASE))
            and not re.search(r"\b(?:is|was)\s+(?:met|reached|achieved)\b", text[match.end():statement_end(text, match.end())], re.IGNORECASE))


def statement_start(text: str, position: int) -> int:
    """Where the statement around this position starts."""
    return max((m.end() for m in BOUNDARY.finditer(text, 0, position)), default=0)


def statement_end(text: str, position: int) -> int:
    found = BOUNDARY.search(text, position)
    return found.start() if found else len(text)


def level_at(sentence: Sentence, start: int, end: int, facts: Facts) -> Optional[Level]:
    """The level the text between start and end is about: the one named in it, else the one in
    brackets right after it ("81% (monitor)"), else the last one named before it, else the next one in the sentence, else the one in the sentence before.
    Without any of these it is the level in ``chance``."""
    inside = LEVEL.findall(sentence.text[start:end])
    before = LEVEL.findall(sentence.text[:start])
    after = LEVEL.findall(sentence.text[end:])
    beside = _LEVEL_BESIDE.findall(sentence.text[end:])
    earlier = set(LEVEL.findall(sentence.before))
    word = (inside[:1] or beside or before[-1:] or after[:1] or (list(earlier) if len(earlier) == 1 else []) or [None])[0]
    return facts.levels[word] if word in facts.levels else facts.headline
