"""Output check, signal step "numbers": every number is in the facts, and in its own role.

The shared numbers step only asks whether a number is somewhere in the facts. Signal facts
have few numbers, and a swap changes the meaning ("a 50% chance, above the 53% needed"), so
here each number is read with its unit and compared with the one fact it can be:

- a percentage: the chance needed when a word such as "needed" or "at least" belongs to it,
  else the chance. With several levels, those of the level the text is about;
- years: the years requested when a word such as "requested" belongs to it, else the years used;
- months, weeks or periods: the horizon, in the unit of the forecast's period;
- a percentile and a number of standard deviations: those of the threshold rule;
- any other number is rejected, also a number of cases, a distance in percentage points, a
  fraction ("half", "one in two") and a number in the facts without its unit.

"All" or "none" of the forecast samples counts as a chance of 100% or 0%. A judged reply must
give both the chance and the chance needed. Dates are read by the "place_and_period" step.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from chap_llm.check.parse import Explanation
from chap_llm.check.signal.period import sentences_without_dates
from chap_llm.check.signal.text import Facts, Sentence, level_at

_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
_IN_WORDS = re.compile(
    r"\bhalf\b|\bnil\b|\bdecades?\b|\bdozens?\b|\bmany (?:past |previous )?years\b|\b(?:quartile|decile|quintile)s?\b|\b(?:a|1|one|2|3)[- ](?:third|quarter)s?\b"
    r"|\b(?:one|\d+)(?: chance)? in (?:every )?\d{1,3}\b(?!%)", re.IGNORECASE)
_NO_YEARS = re.compile(
    r"\b(?:no|without(?: any)?) (?:(?:usable|reported|available|past|previous) )*(?:years|past data|data from past)\b(?!(?:\s+of past data)?\s+(?:is|are|was|were)\s+missing)"
    r"|\b0 (?:\w+ )?years\b", re.IGNORECASE)
_NONE_MISSING = re.compile(r"\bno (?:\w+ ){0,3}?(?:years|data) (?:is|are|was|were) missing\b", re.IGNORECASE)
_TOO_FEW_YEARS = re.compile(
    r"\b(?:too (?:little|few|short)|not (?:long )?enough|no enough|insufficient) (?:(?:usable|available|past|previous|years of) )*(?:data|years)\b", re.IGNORECASE)
_FEWER_YEARS = re.compile(r"\bfewer (?:past )?years\b", re.IGNORECASE)
_ALL_YEARS = re.compile(r"\ball (?:of )?(?:the )?(?:available |past |previous )+(?:years|data)\b", re.IGNORECASE)
_ALL_REQUESTED = re.compile(r"\b(?<!not )all (?:of )?(?:the )?(?:\d+ )?(?:requested )?years\b", re.IGNORECASE)
_SAMPLES = r"(?: of)?(?: the| its)?(?: model's| MODEL's)?(?: forecast)? (?:samples|simulations|scenarios)\b"
_ALL_SAMPLES = re.compile(rf"\b(?<!not )(?:all|every one){_SAMPLES}|\b(?<!not )every (?:forecast )?sample\b", re.IGNORECASE)
_NO_SAMPLES = re.compile(rf"\b(?:none|no){_SAMPLES}|\bno (?:forecast )?sample\b", re.IGNORECASE)

# ── which number belongs to "needed" ──────────────────────────────────────────

# Words that end what is said about a number: "53%, above the ..." says nothing more on the 53%.
_NEXT_PART = re.compile(
    r"[,;:().]|\b(?:and|but|while|so|which|where|compared|against|versus|above|below|over|under|exceed\w*|than|short|just|"
    r"met|meets?|meeting|reach\w*|satisf\w+|fulfil\w*|clear(?:s|ed)|pass(?:es|ed)|surpass\w*|equal\w*|match\w*|beat\w*|enough|sufficient|"
    r"because|that(?! (?:(?:is|was) (?:needed|required)|the (?:signal )?policy)))\b", re.IGNORECASE)
_NEEDED = re.compile(
    r"\b(?:need(?:ed|s)?|requir(?:ed|es?|ement|ing)|necessary|minimum|limit|cut-?off|call(?:s|ed) for|ask(?:s|ed) for|"
    r"at least|or (?:more|higher|above)|must|signal threshold|threshold of|raised (?:only )?(?:when|if|once))\b", re.IGNORECASE)
_NEEDED_AFTER = re.compile(rf"{_NEEDED.pattern}|^\s*(?:mark|threshold)\b", re.IGNORECASE)
_GIVEN = re.compile(
    r"\b(?:gave|gives?|giving|shows?|showed|estimate\w*|predict\w*|got|actual\w*|came|stood|calculated|only|here|reached|"
    r"met|exceeded|passed|missed)\b", re.IGNORECASE)
_COMPARED_WITH = re.compile(
    r"\b(?:above|over|below|under|exceed\w*|against|versus|compared (?:with|to)|than|short of|pass(?:ed|es|ing)|surpass\w*)"
    r"\s+(?:(?:the|a|an|its|only|just)\s+)*$", re.IGNORECASE)
_NEEDED_RIGHT_BEFORE = re.compile(rf"(?:{_NEEDED.pattern})\s+(?:(?:is|was|of|an?|the|only|just)\s+)*$", re.IGNORECASE)

_REQUESTED = re.compile(r"\b(?:request(?:ed|s)?|ask(?:s|ed) for|call(?:s|ed) for|want(?:s|ed)|intended|planned)\b", re.IGNORECASE)
_USED = re.compile(r"\b(?:used|only|based)\b", re.IGNORECASE)
_INSTEAD_OF = re.compile(r"(?:\b(?:instead of|rather than|not)|^\s*(?:out\s+)?of)\s+(?:(?:the|a|its)\s+)?$", re.IGNORECASE)
# "2 of the requested 5", "2 years instead of the 5": what follows is about the next number
_NEXT_YEARS = re.compile(
    r"[,;:().]|\b(?:and|but|while|instead|rather)\b|\b(?:out )?of (?:the )?(?:requested |planned |intended )?$", re.IGNORECASE)

# ── units ─────────────────────────────────────────────────────────────────────

_YEARS = re.compile(
    r"\s*-?\s*(?:(?:most|recent|past|previous|prior|earlier|last|full|usable|available|requested|calendar)\s+)*years?\b", re.IGNORECASE)
_AHEAD = re.compile(r"\s*-?\s*(month|week|period)s?\b", re.IGNORECASE)
_PERCENTILE = re.compile(r"(?:st|nd|rd|th)?[\s-]+percentiles?\b", re.IGNORECASE)
_DEVIATIONS = re.compile(r"\s*(?:times (?:the )?)?(?:standard deviations?|SDs?)\b", re.IGNORECASE)
_LEVELS = re.compile(r"\s*(?:signal\s+)?levels\b", re.IGNORECASE)
_DISTANCE = re.compile(r"\s*(?:-?\s*points?\b|(?:above|below|higher|lower|short|over|under|more|less)\b)", re.IGNORECASE)
# "88% of people", "88% accurate": a share of something else than the forecast samples
_SHARE_OF_OTHER = re.compile(
    r"\s*(?:of\s+(?!(?:the |its |all )*(?:model's |MODEL's )?(?:forecast )?(?:samples|simulations|scenarios|forecasts)\b)|accura\w+|correct|reliable)", re.IGNORECASE)
# "2 of the 5 requested years", "only 2 were used": the unit is not next to the number
_YEARS_NEARBY = re.compile(r"\s*(?:(?:of|out of|were|was|instead|rather|requested|used|available)\b|[,.)]|$)", re.IGNORECASE)


def check_numbers(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    signal = Facts.read(facts)
    problems: list[str] = []
    given: set[str] = set()
    for sentence in sentences_without_dates(explanation, signal):
        found = [*_wrong_numbers(sentence, facts, signal, given), *_wrong_words(sentence, facts, signal)]
        problems += [f"{sentence.where}: {problem}" for problem in dict.fromkeys(found)]
    if signal.headline is not None:
        problems += [f"The reply does not give {role} from the facts."
                     for role in ("the chance", "the chance needed") if role not in given]
    return problems


def _wrong_words(sentence: Sentence, facts: dict[str, Any], signal: Facts):
    text, rule = sentence.text, facts["threshold_rule"]
    if _IN_WORDS.search(text):
        yield "a number is written as a fraction or in words such as decade; use the numbers in the facts."
    if _NONE_MISSING.search(text) and (signal.headline is None or "short_baseline" in facts["caveats"]):
        yield "the text says no past data is missing, but the facts do not."
    if rule is not None:
        yield from _wrong_words_on_years(text, rule, signal)
    # no rule: no level could be judged. "Not enough past data" is true then, the rest is not known
    elif any(pattern.search(text) for pattern in (_NO_YEARS, _FEWER_YEARS, _ALL_YEARS, _ALL_REQUESTED)):
        yield "the text says how many years of past data there were, but the facts do not."
    for pattern, percent in ((_ALL_SAMPLES, 100), (_NO_SAMPLES, 0)):
        for match in pattern.finditer(text):
            level = level_at(sentence, match.start(), match.end(), signal)
            if level is None or level.percent != percent:
                yield "the text says all or none of the forecast samples, against the chance in the facts."


def _wrong_words_on_years(text: str, rule: dict[str, Any], signal: Facts):
    used, requested = rule["baseline_years_used"], rule.get("baseline_years_requested")
    if used > 0 and _NO_YEARS.search(text):
        yield "the text says there were no years of past data, but the facts give some."
    # not judged with some years: they were too few, so the text may say so
    if used > 0 and signal.headline is not None and _TOO_FEW_YEARS.search(text):
        yield "the text says there were too few years of past data, but a threshold was computed."
    if (requested is None or used == requested) and _FEWER_YEARS.search(text):
        yield "the text says fewer years were used than requested, but the facts do not."
    if requested is not None and used == requested and _ALL_YEARS.search(text):
        yield "the text says all past years were used, but the facts say a fixed number was requested."
    if requested is not None and used < requested and _ALL_REQUESTED.search(text):
        yield "the text says all the requested years were used, but the facts give fewer."


def _wrong_numbers(sentence: Sentence, facts: dict[str, Any], signal: Facts, given: set[str]):
    text, rule = sentence.text, facts["threshold_rule"] or {}
    if signal.headline is not None and signal.headline.percent != 0:
        # "low, but not zero", "low is not the same as zero"
        text = re.sub(r"\bnot (?:the same as |equal to )?0\b(?!%)", "not none", text)
    numbers = list(_NUMBER.finditer(text))
    said_until = 0  # the text up to here belongs to an earlier number
    for i, match in enumerate(numbers):
        value, shown = float(match.group().replace(",", "")), match.group()
        next_number = numbers[i + 1].start() if i + 1 < len(numbers) else len(text)
        before, after = text[said_until:match.start()], text[match.end():next_number]
        said_until = match.end()
        if after.startswith("%"):
            own = _until(_NEXT_PART, after[1:])
            if text[next_number:].partition("%")[0].replace(".", "").isdigit():
                own = _NEEDED_RIGHT_BEFORE.sub("", own)  # "... the required 50%": said of the next number
            needed = _is_needed(before, own)
            level = level_at(sentence, match.start(), match.end() + 1 + len(own), signal)
            if _NEEDED_AFTER.search(own):
                said_until += 1 + len(own)
            if _DISTANCE.match(after[1:]):
                yield "a distance between two chances is given; it is not in the facts."
            elif _SHARE_OF_OTHER.match(after[1:]):
                yield f"{shown}% is given as a share of something else than the forecast samples."
            elif level is None:
                yield "a chance is given, but the facts say it could not be judged."
            elif value != (level.needed if needed else level.percent):
                yield f"{shown}% is not the {'chance needed' if needed else 'chance'} in the facts."
            elif level == signal.headline:
                given.update(("the chance", "the chance needed") if level.percent == level.needed
                             else ("the chance needed",) if needed else ("the chance",))
        elif (name := _PERCENTILE.match(after)) or re.search(r"\bpercentile\s+(?:of\s+)?$", before, re.IGNORECASE):
            said_until += name.end() if name else 0
            if value != rule.get("percentile"):
                yield f"{shown} is not the percentile in the facts."
        elif _DEVIATIONS.match(after):
            if value != rule.get("std_multiplier"):
                yield f"{shown} is not the number of standard deviations in the facts."
        elif unit := _AHEAD.match(after):
            own_unit = "week" if facts["forecast"]["period"][5].isalpha() else "month"
            if value != facts["forecast"]["horizon"] or unit.group(1).lower() not in (own_unit, "period"):
                yield f"{shown} {unit.group(1).lower()}s is not the horizon in the facts."
        elif _LEVELS.match(after) and signal.every_level:
            if value != len(signal.levels):
                yield f"{shown} is not the number of levels in the facts."
        elif _YEARS.match(after) or (_YEARS_NEARBY.match(after) and re.search(r"\byears?\b", text, re.IGNORECASE)):
            own = _until(_NEXT_YEARS, after)
            asked_before = _REQUESTED.search(before) and not _USED.search(_after_last(_REQUESTED, before))
            requested = bool(_REQUESTED.search(own) or _INSTEAD_OF.search(before) or asked_before)
            if _REQUESTED.search(own):
                said_until += len(own)
            if value != rule.get("baseline_years_requested" if requested else "baseline_years_used"):
                yield f"{shown} is not the number of years {'requested' if requested else 'used'} in the facts."
        else:
            yield f"{shown} is not in the facts, or is written without what it measures."


def _is_needed(before: str, own: str) -> bool:
    """Whether a percentage is the chance needed: from the words right after it, else before it."""
    if _NEEDED_AFTER.search(own) or _NEEDED_RIGHT_BEFORE.search(before):
        return True
    if re.match(r"\s*(?:chance|probability|likelihood)\b", own, re.IGNORECASE):
        return False  # "against a 53% chance": it says itself what it is
    if _COMPARED_WITH.search(before):
        return True
    return bool(_NEEDED.search(before)) and not _GIVEN.search(_after_last(_NEEDED, before))


def _until(pattern: re.Pattern[str], text: str) -> str:
    """The text before the first match, or all of it."""
    match = pattern.search(text)
    return text[:match.start()] if match else text


def _after_last(pattern: re.Pattern[str], text: str) -> str:
    end: Optional[int] = None
    for match in pattern.finditer(text):
        end = match.end()
    return text if end is None else text[end:]
