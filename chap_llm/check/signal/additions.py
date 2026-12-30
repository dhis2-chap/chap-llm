"""Output check, signal step "additions": no invented cause, no advice, no change over time, and
nothing that is for the LLM and not for the reader.

The facts give no cause for a high or low chance, no earlier chance and nothing on what to do, so any of these
words comes from the LLM itself. A plain word list: it does not catch a cause or advice worded
without them ("people move around more at this time of year").

Not for the reader: an instruction copied from the prompt ("..., so do not list them here"), and a
code word from the facts ("clearly_reached"). Seen in the run of 2026-12-29. The shared step
"statuses" allows a code word that is in the facts; here none is allowed.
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

# "added separately in fixed wording, so do not list them here", "Say in plain words that ..."
_INSTRUCTION = re.compile(
    r"\b(?:added|written) separately\b|\bfixed (?:wording|sentences?)\b|\bJSON\b"
    # an order, so without a subject: "the facts do not say why" is fine
    r"|(?:[,;:]\s*|\bso\s+)do not (?:list|write|say|name|give|mention|contradict|round|describe|define)\b"
    r"|^(?:do not|never|say|write|give|name|leave out|use only|go through)\b|^(?:one|1|one or two|1 or 2)(?: plain)? sentences?:", re.IGNORECASE)
_CODE_WORD = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b", re.IGNORECASE)


def check_additions(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    model = str((facts.get("model") or {}).get("name") or "").lower()
    for sentence in sentences(explanation, Facts.read(facts)):
        if _CAUSE.search(sentence.text):
            problems.append(f"{sentence.where}: a possible cause is named; the facts give none.")
        if _ADVICE.search(sentence.text):
            problems.append(f"{sentence.where}: the text gives advice; the facts give none.")
        if _CHANGE.search(sentence.text):
            problems.append(f"{sentence.where}: the forecast is compared with an earlier one; the facts have only this one.")
        if _INSTRUCTION.search(sentence.text):
            problems.append(f"{sentence.where}: an instruction from the prompt is copied into the text.")
        # a part of the model's name is not a code word; "C_SUM" reads as the method's name
        if any(word.lower() != "c_sum" and word.lower() not in model for word in _CODE_WORD.findall(sentence.text)):
            problems.append(f"{sentence.where}: a code word from the facts is written instead of plain words.")
    return list(dict.fromkeys(problems))
