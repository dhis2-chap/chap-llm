"""Output check, signal step "caveats": the text does not contradict a caveat written by code.

Code adds the caveats after the reply ("this result comes from a test on past data"), so a
reply that says the opposite would leave the reader with both. Only the caveats in the facts
are read. The other caveats are about the outcome, how close it was and how certain an outbreak
is, which have their own steps.
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation
from chap_llm.check.signal.text import NEGATION, Facts, sentences, statement_end, statement_start

_THE_COUNTRY = r"(?:country|ministry|minister|government|nation|national|health authorit(?:y|ies)|authorities)"
_FIRM = r"(?:reliable|robust|stable|solid|trustworthy|dependable|accurate|well[- ]established|well[- ]founded)"

# caveat code -> what contradicts it
_CONTRADICTS = {
    "backtest_signal": re.compile(r"\blive (?:forecast|signal|result)s?\b|\breal[- ]time\b|\bcurrent (?:situation|forecast)\b", re.IGNORECASE),
    "default_policy": re.compile(
        rf"\b(?:policy|rules?|threshold)\b[^.;,]{{0,30}}?\b(?:set|chosen|decided|defined|approved|adopted|made) by (?:the )?(?:\w+ )?{_THE_COUNTRY}\b"
        rf"|\b{_THE_COUNTRY}(?:'s)? (?:own )?(?:signal )?policy\b|\b{_THE_COUNTRY} (?:has )?(?:set|chose|decided|defined|approved|adopted)\b", re.IGNORECASE),
    "short_baseline": re.compile(
        rf"\bthreshold\b[^.;,]{{0,20}}?\b(?:is|was|remains?|be)\s+(?:(?:very|quite|still|also|therefore)\s+)*{_FIRM}\b|\b{_FIRM} (?:outbreak )?threshold\b"
        r"|\b(?:enough|plenty of|sufficient|many|a long history of) (?:years of )?(?:past )?(?:data|years)\b", re.IGNORECASE),
}


def check_caveats(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    problems = []
    for sentence in sentences(explanation, Facts.read(facts)):
        for code, pattern in _CONTRADICTS.items():
            if code in facts["caveats"] and any(not _denied(sentence.text, m) for m in pattern.finditer(sentence.text)):
                problems.append(f"{sentence.where}: the text contradicts the caveat {code}.")
    return list(dict.fromkeys(problems))


def _denied(text: str, match: re.Match[str]) -> bool:
    statement = text[statement_start(text, match.start()):statement_end(text, match.end())]
    # "says nothing about the current situation"
    return bool(NEGATION.search(statement) or re.search(r"\b(?:nothing|nobody)\b", statement, re.IGNORECASE))
