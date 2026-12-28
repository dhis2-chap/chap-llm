"""Output check, signal step "additions": no invented cause, no advice, no change over time.

The facts give no cause for a high or low chance, no earlier chance and nothing on what to do, so any of these
words comes from the LLM itself. A plain word list: it does not catch a cause or advice worded
without them ("people move around more at this time of year").
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation
from chap_llm.check.signal.text import Facts, sentences

_CAUSE = re.compile(
    r"\b(?:rain\w*|temperatures?|humid\w*|weather|climat\w*|flood\w*|monsoon|mosquito\w*|vaccin\w*|sanitation|hygiene|"
    r"bed ?nets?|travel\w*|migration|immunity)\b", re.IGNORECASE)
_ADVICE = re.compile(
    r"\brecommend\w*|\baction (?:is|may be) (?:needed|required|necessary)\b|\b(?:we|is|are) advised?\b|\badvisable\b|\bstay vigilant\b|\bvigilance\b|\btake (?:\w+ )?(?:action|measures|steps|precautions)\b"
    r"|\b(?:should|must|needs? to|ought to)\s+(?:\w+\s+)?(?:prepare|act|deploy|increase|strengthen|monitor|allocate|take|ensure|remain|"
    r"stay|consider|plan|start|keep|continue|watch|investigate|respond|be (?:ready|prepared|alert|vigilant))\b", re.IGNORECASE)

_CHANGE = re.compile(
    r"\bchance\s+(?:has\s+)?(?:doubled|tripled|increased|risen|rose|decreased|dropped|grown|grew)\b|\bthan (?:the )?(?:last|previous|before)\b",
    re.IGNORECASE)


def check_additions(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for sentence in sentences(explanation, Facts.read(facts)):
        if _CAUSE.search(sentence.text):
            problems.append(f"{sentence.where}: a possible cause is named; the facts give none.")
        if _ADVICE.search(sentence.text):
            problems.append(f"{sentence.where}: the text gives advice; the facts give none.")
        if _CHANGE.search(sentence.text):
            problems.append(f"{sentence.where}: the forecast is compared with an earlier one; the facts have only this one.")
    return list(dict.fromkeys(problems))
