"""Output check, signal step "threshold_rule": how the outbreak threshold was set.

The reply names the method in the facts and no other, and says how many years of past data it
used (the "numbers" step compares the number). For the decision maker code writes both in a
caveat, so nothing is required there; a wrong method is still rejected.

When nothing was judged there is no threshold, so the reply may name the method and the years,
but not say that a threshold was set or what it is based on. With several levels and none judged
the facts give no rule, since each level has its own: then the reply names no method.

The outbreak threshold may not be called provisional or unvalidated: the facts say that of the
limit between a clear and an uncertain result (caveat ``thresholds_unvalidated``).
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation
from chap_llm.check.signal.period import sentences_without_dates
from chap_llm.check.signal.text import NEGATION, Facts, statement_end, statement_start

STATED_BY_CODE = ("decision_maker",)

_METHODS = {
    "percentile": re.compile(r"\bpercentiles?\b", re.IGNORECASE),
    "seasonal": re.compile(r"\bseasonal\b(?!\s+(?:pattern|variation|change|peak|disease|factor|trend)s?\b)", re.IGNORECASE),
    "c_sum": re.compile(r"\bc[-\s_]?sum\b|\bcumulative sums?\b", re.IGNORECASE),
}
# The seasonal and C-SUM thresholds are both a mean plus standard deviations; a percentile is not.
_MEAN = re.compile(
    r"\b(?:the|a|an|plus|past|monthly|weekly) (?:mean|average)\b|\bmean (?:of|plus)\b|"
    r"\b(?:\d+-year|historical|long[- ]term|multi-?year|yearly|annual|previous|usual|normal|simple|typical|overall) (?:monthly |weekly )?(?:mean|average)\b|\baverage (?:of|plus|number)\b|\bstandard deviations?\b",
    re.IGNORECASE)
_OTHER = re.compile(
    r"\bmedian\b|\bmoving average\b|\bfixed (?:threshold|number)\b|\bmaximum\b|\b(?:highest|largest) (?:value|number)\b", re.IGNORECASE)

# "the threshold was set with ...", "it is based on 1 year of past data"
_THRESHOLD_SET = re.compile(
    r"\bthreshold\b[^.;:,]{0,30}?\b(?:(?:is|was|has been)\s+(?:\w+\s+){0,2}?(?:set|based|computed|calculated|defined|determined|derived|taken|the|an?)|"
    r"comes?|came|uses?|used|rests?|relies|equals|corresponds)\b|\b(?:is|was) based on\b", re.IGNORECASE)
# What an outbreak threshold is, as the prompt says it; not that one was set
_DEFINITION = re.compile(
    r"threshold (?:is|means) (?:the|a) (?:number|level) of (?:reported )?cases (?:that (?:counts?|would count|is (?:considered|seen))|above which)\b", re.IGNORECASE)
# "the method the signal policy uses for an outbreak threshold is the C-SUM method" names the method only
_METHOD_FOR = re.compile(r"\bmethod\b[^.;:,]*\bfor (?:an|the) outbreak $", re.IGNORECASE)
_IS_A_METHOD = re.compile(r"threshold is (?:the )?(?:c[-\s_]?sum|percentile|seasonal)\b", re.IGNORECASE)
_NOT_REALLY = re.compile(
    r"\b(?:would|could|should|may|might|if|whether|when|before|normally|usually|to be|needs?|needed|requires?|required|too (?:few|little|short))\b", re.IGNORECASE)

_PROVISIONAL = re.compile(
    r"\bthresholds?\b(?:\s+(?:used|itself|here))?\s+(?:is|are|was|were|has|have)\s+(?:(?:also|only|still|not|been|a)\s+)*"
    r"(?:provisional|unvalidated|validated|preliminary|temporary)\b"
    r"|\b(?:provisional|unvalidated|preliminary|temporary) (?:outbreak )?thresholds?\b", re.IGNORECASE)


def check_threshold_rule(explanation: Explanation, facts: dict[str, Any], audience: str) -> list[str]:
    signal = Facts.read(facts)
    found = [sentence.text for sentence in sentences_without_dates(explanation, signal)]
    text = " ".join(found)
    rule = facts["threshold_rule"]
    strategy = rule["strategy"] if rule else None
    problems: list[str] = []
    others = [pattern for name, pattern in _METHODS.items() if name != strategy] + [_OTHER]
    if strategy in ("percentile", None):
        others.append(_MEAN)
    if any(pattern.search(text) for pattern in others):
        problems.append(f"The reply gives another method for the outbreak threshold than the facts ({strategy or 'none given'}).")
    if signal.headline is None and any(_says_it_was_set(sentence) for sentence in found):
        problems.append("The reply describes an outbreak threshold, but none could be computed.")
    if _PROVISIONAL.search(text):
        problems.append("The outbreak threshold is called provisional; the facts say that of the limit between a clear and an uncertain result.")
    if rule and audience not in STATED_BY_CODE:
        used = rule["baseline_years_used"]
        if not _METHODS[strategy].search(text):
            problems.append(f"The reply does not name the method for the outbreak threshold ({strategy}).")
        number = rf"\b{used}\b(?!%|\s*(?:months?|weeks?|periods?|standard)\b)"
        if used > 0 and not re.search(rf"{number}[^.]*\byears?\b|\byears\b[^.]*{number}", text, re.IGNORECASE):
            problems.append(f"The reply does not say how many years of past data were used ({used}).")
    return problems


def _says_it_was_set(sentence: str) -> bool:
    for match in _THRESHOLD_SET.finditer(sentence):
        if _DEFINITION.match(sentence, match.start()):
            continue
        if _METHOD_FOR.search(sentence[:match.start()]) and _IS_A_METHOD.match(sentence, match.start()):
            continue
        statement = sentence[statement_start(sentence, match.start()):statement_end(sentence, match.end())]
        if not (NEGATION.search(statement) or _NOT_REALLY.search(statement)):
            return True
    return False
