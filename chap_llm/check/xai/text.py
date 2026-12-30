"""Reading an XAI reply: sentences, clauses, and which input a piece of text names.

Shared by the XAI check steps. Everything here is deliberately cautious: when a piece
of text cannot be read with certainty, the helpers report "nothing found", so a check
built on them can miss a problem but should not report one that is not there.

How an input from the facts is recognised in the text (``Input``): the facts give each
input as plain words, with the period of a history segment ("cases in 2009-04 to
2010-12"). The text names that input when one sentence (or clause) has
- every word of the name except small words ("in", "to"), compared without a plural
  "s", so "cases" is named by "case". A qualifier ("mean", "max") is never dropped: the
  facts layer keeps one only when another input shares the remaining words, and that
  input may be missing from these facts (the district health officer's and the decision
  maker's facts list the main drivers only), so "mean temperature" is not named by
  "temperature" or by "max temperature";
- every period in the name, with its month (or week): "cases in 2009-04 to 2010-12"
  is named by "cases from 2009-04 to 2010-12" or "cases in April 2009 to December
  2010", but not by "cases in 2009-07 to 2010-12" (another segment) or by "recent
  cases" (which does not say which period, and so which input, is meant);
- every forecast period in the name ("rainfall in forecast period 2" is not named by
  "rainfall in forecast period 3");
- every ordinal in the name ("2nd"); a name without one is not named by words that
  follow an ordinal, so "cases, most recent period" is not named by "cases, 2nd most
  recent period".

Known limit: a driver named "rainfall" is still named by "total rainfall" when the
facts do not list a "total rainfall" input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Optional

_WORD = re.compile(r"[^\W\d_]+")
_YEAR = re.compile(r"(?<!\d)(1[89]\d\d|2\d\d\d)(?!\d)")
# A chap period: a year, a year and month ("2009-04"), a day ("2024-01-05"), or a year and
# week, Monday-start ("2024-W03") or Sunday-start ("2024-S03"), as chap-core writes them.
_PERIOD = re.compile(r"(?<![\d-])(?:1[89]\d\d|2\d\d\d)(?:-(?:[WS]\d{1,2}|\d{2}(?:-\d{2})?))?(?![\d-])", re.IGNORECASE)
# "forecast period 2", "forecast periods 2 and 3": the step numbers of a split future input
_FORECAST_PERIODS = re.compile(r"\bforecast\s+periods?\s+(\d+(?:\s*(?:,|and|to|-)\s*\d+)*)", re.IGNORECASE)
_STEP_RANGE = re.compile(r"(\d+)\s*(?:to|-)\s*(\d+)")
# A wider range is not expanded (only its two ends count): no forecast has this many
# steps, and expanding "1 to 999999999" would hang the check.
MAX_RANGE = 100
# "soil moisture (2)": the facts number names whose words collide
_NUMBER = re.compile(r"\((\d+)\)")
_MONTHS = {name: i for i, names in enumerate([
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
    ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
    ("october", "oct"), ("november", "nov"), ("december", "dec")], start=1) for name in names}
_MONTH_YEAR = re.compile(r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?\s+(1[89]\d\d|2\d\d\d)\b",
                         re.IGNORECASE)
_ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
# an ordinal and the recency words after it: "2nd most recent period" (not "the 1st,
# cases in ...": a name after an ordinal is kept)
_ORDINAL_PHRASE = re.compile(
    r"\b\d+(?:st|nd|rd|th)\b(?:\W+(?:most|recent|latest|last|previous|periods?)\b){1,3}", re.IGNORECASE
)
# Not after a month abbreviation before a year: "Apr. 2009" is one name.
_SENTENCE_END = re.compile(
    r"(?<=[.!?;])(?<!\b(?:jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\.)(?<!\bsept\.)\s+"
    r"|(?<=\b(?:jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\.)\s+(?!\d{4}\b)"
    r"|(?<=\bsept\.)\s+(?!\d{4}\b)",
    re.IGNORECASE,
)
# Words that join two statements, each with its own subject: "rainfall pushed it down,
# while recent cases pushed it up". A comma or "and" is not a split: in "rainfall
# increased, which lowered the forecast" both halves are about the same thing.
_CLAUSE_SPLIT = re.compile(r";|\b(?:while|whilst|whereas|but|although|though)\b", re.IGNORECASE)

_SMALL_WORDS = {"in", "to", "the", "of", "from", "and", "for", "on", "at", "a", "an", "over", "during"}

# A contrast and what it contrasts, up to the next comma: "rainfall, unlike humidity,
# pushed it down", "unlike a close fit, this weak fit ...". The contrasted part makes no
# statement, so the checks for wrong statements remove it before reading.
CONTRAST_PHRASE = re.compile(
    r"\b(?:unlike|rather than|as opposed to|instead of|different from|not the same as)\b[^,.;]*", re.IGNORECASE
)

# Words that make a sentence hypothetical or deny it in other words: "a good fit would be
# needed", "whether rainfall leads to outbreaks is a separate question", "a causal reading
# is unwarranted". A check for a wrong claim skips such a sentence (it may miss, never reject).
HEDGE = re.compile(
    r"\b(?:would|could|might|whether|if|unless|needed|without|invalid|unwarranted|overstat\w*|"
    r"unproven|speculative|cannot)\b",
    re.IGNORECASE,
)
# The prompt's own "..., not what causes outbreaks" at the end of a sentence: it denies a
# cause, not the rest of the sentence ("the explanation is full, and it shows what the model
# relied on, not what causes outbreaks"). Removed before a sentence is tested for NEGATION.
# Only after a comma or dash: "X is not what causes outbreaks" keeps its negation.
NOT_WHAT_CAUSES = re.compile(r"\s*[,–—-]\s*(?:and\s+)?not\s+what\s+caus\w*\b[^.;]*", re.IGNORECASE)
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
    return {p.upper() for p in _PERIOD.findall(_month_years_as_periods(text))}  # "2024-w03" is "2024-W03"


def forecast_steps(text: str) -> set[str]:
    """The forecast periods a text names: "forecast periods 2 and 3" -> {"2", "3"};
    a range "forecast periods 2 to 4" -> {"2", "3", "4"}."""
    steps: set[str] = set()
    for m in _FORECAST_PERIODS.finditer(text):
        listed = m.group(1)
        for a, b in _STEP_RANGE.findall(listed):
            first, last = int(a), int(b)
            if 0 <= last - first <= MAX_RANGE:
                steps |= {str(n) for n in range(first, last + 1)}
            else:
                steps |= {a, b}
        steps |= set(re.findall(r"\d+", _STEP_RANGE.sub(" ", listed)))
    return steps


def ordinals(text: str) -> set[str]:
    return {o.lower() for o in _ORDINAL.findall(text)}


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s.strip()]


def clauses(text: str) -> list[str]:
    """Every clause of every sentence: the sentences, split at "while", "but", ";" and similar."""
    return [c for s in sentences(text) for c in _CLAUSE_SPLIT.split(s) if c.strip()]


# "past cases", "earlier rainfall": the name of a driver without its period
_PAST_WORD = re.compile(r"\b(?:past|previous|prior|earlier|recent|historical|lagged)\s+", re.IGNORECASE)
_IN_PAST_CASES = re.compile(r"\bin\s+$", re.IGNORECASE)


@dataclass(frozen=True)
class Input:
    """An input named in the facts: a main driver (with its direction) or a not-reliable input."""

    name: str
    direction: Optional[str]  # "up" or "down" for a main driver; None for a not-reliable input
    key_words: frozenset[str]
    periods: frozenset[str]
    ordinals: frozenset[str]
    steps: frozenset[str]  # forecast periods
    number: Optional[str] = None  # "2" for "soil moisture (2)"
    longer: tuple[str, ...] = ()  # other names in the facts that contain this one

    @classmethod
    def from_name(cls, name: str, direction: Optional[str] = None, others: tuple[str, ...] = ()) -> Input:
        """Every word of the name counts (see the module docstring). ``others``: the other
        names in the facts; a mention of one that contains this name ("mean temperature"
        for "temperature", "soil moisture (2)" for "soil moisture") does not name this one."""
        number = _NUMBER.search(name)
        longer = tuple(o for o in others if o != name and _contains(o, name))
        return cls(name=name, direction=direction,
                   key_words=_all_words(_NUMBER.sub(" ", _PERIOD.sub(" ", _FORECAST_PERIODS.sub(" ", name)))),
                   periods=frozenset(periods(name)), ordinals=frozenset(ordinals(name)),
                   steps=frozenset(forecast_steps(name)), number=number.group(1) if number else None,
                   longer=longer)

    def named_in(self, text: str) -> bool:
        if not self.key_words:
            return False
        if not self.ordinals:
            text = _ORDINAL_PHRASE.sub(" ", text)  # "2nd most recent period" is another input
        if self.longer:
            text = _month_years_as_periods(text)
            for other in self.longer:
                text = _loose_phrase(other).sub(" ", text)  # "mean temperature" is another input
        if self.number is not None and f"({self.number})" not in text:
            return False
        return (self.key_words <= words(text) and self.periods <= periods(text)
                and self.ordinals <= ordinals(text) and self.steps <= forecast_steps(text))

    def named_loosely_in(self, text: str) -> bool:
        """The name without its period, forecast period, ordinal or number, right after a word
        for the past: "past cases" for "cases in 2009-04 to 2010-12". Looser than
        ``named_in``, so it may find a mention that is not this input: used only to skip a
        clause, never to fail a reply. A bare word ("cases" in "the predicted cases") is not
        a mention, nor is a longer name ("past mean temperature")."""
        for past in _PAST_WORD.finditer(text):
            if _IN_PAST_CASES.search(text[:past.start()]):
                continue  # "in previous cases": instances, not the input
            after = re.findall(r"[^\W_]+", text[past.end():])[:len(self.key_words)]
            if self.key_words and words(" ".join(after)) == self.key_words:
                return True
        return False

    def named_closely_in(self, text: str) -> bool:
        """``named_in``, and a name with a period, forecast period, ordinal or more than one
        word must also be written as one phrase, so another name cannot lend it its period: "rainfall in
        forecast period 2 and temperature in forecast period 3" does not name "rainfall in
        forecast period 3". Stricter, so it may miss a wording: used where a match fails a
        reply (a not-reliable input given a direction)."""
        if not self.named_in(text):
            return False
        if not (self.periods or self.steps or self.ordinals or len(self.key_words) > 1):
            return True
        if not self.ordinals:
            text = _ORDINAL_PHRASE.sub(" ", text)  # "2nd most recent period" is another input
        return bool(_loose_phrase(self.name).search(_month_years_as_periods(text)))


def _phrase(name: str) -> re.Pattern[str]:
    """A name as it may be written in a reply: its words in order, any spacing or
    punctuation between them, a plural "s" optional."""
    parts = [re.escape(p) for p in re.findall(r"\(\d+\)|[^\W_]+(?:-[^\W_]+)*", name)]
    return re.compile(r"(?<!\w)" + r"\W+".join(p + (r"s?" if p[-1].isalpha() else "") for p in parts) + r"(?!\w)",
                      re.IGNORECASE)


def without_names(text: str, names: Iterable[str]) -> str:
    """The text with these names (as ``_phrase`` reads them) removed."""
    for name in names:
        text = _phrase(name).sub(" ", text)
    return text


def input_names(facts: dict[str, Any]) -> tuple[str, ...]:
    """Every input name in the facts: the main drivers and the not-reliable inputs."""
    return _names(facts)


def _loose_phrase(name: str) -> re.Pattern[str]:
    """A longer name as a reply may word it: its words other than small words, in order,
    with up to two other words between ("rainfall from 2009-04 to 2010-12" for "rainfall
    in 2009-04 to 2010-12", "temperature in the most recent period" for "temperature,
    most recent period")."""
    parts = [p for p in re.findall(r"\(\d+\)|[^\W_]+(?:-[^\W_]+)*", name) if p.lower() not in _SMALL_WORDS]
    pieces = [re.escape(p) + (r"s?" if p[-1].isalpha() else "") for p in parts]
    return re.compile(r"(?<!\w)" + r"(?:\W+[^\W_]+){0,2}?\W+".join(pieces) + r"(?!\w)", re.IGNORECASE)


def _month_years_as_periods(text: str) -> str:
    """ "April 2009" -> "2009-04", as in ``periods``."""
    return _MONTH_YEAR.sub(lambda m: f"{m.group(2)}-{_MONTHS[m.group(1).lower()]:02d}", text)


def _contains(longer: str, name: str) -> bool:
    """Whether a mention of ``longer`` also reads as a mention of ``name``."""
    return len(longer) > len(name) and bool(_phrase(name).search(longer))


def _all_words(name: str) -> frozenset[str]:
    return frozenset(stem(w) for w in _WORD.findall(name) if w.lower() not in _SMALL_WORDS)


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
