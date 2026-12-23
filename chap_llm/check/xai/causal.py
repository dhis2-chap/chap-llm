"""Output check, XAI steps "causal" and "not_causal_stated": reliance, never cause.

LIME shows what the model relied on for one forecast. It does not show what causes
outbreaks. The prompt asks the reply to say so in one sentence, and never to say that
an input causes or leads to outbreaks.

``check_causal`` reports a sentence that
- has a word for cause ("causes", "caused", "causal", ...) and no negation: "rainfall
  causes outbreaks", but not "this does not show what causes outbreaks", "what the
  model relied on rather than (or: as opposed to, different from, unlike) what causes
  outbreaks", "it says nothing about what causes outbreaks", "a non-causal explanation"
  or "causal conclusions need other methods";
- links something to the disease in the world ("because of", "due to", "leads to",
  "results in", "triggers", "is responsible for", next to "outbreaks", "transmission",
  "dengue", ...), with no negation and no word about the model or the forecast:
  "because of rainfall, outbreaks are less likely". "The model's forecast of dengue is
  lower due to rainfall" is about the model, so it is left to the prompt.

``check_not_causal_stated`` reports a reply with no sentence that has both a word for
cause and a negation (or "rather than", "instead of", "as opposed to", "different from",
"unlike", "nothing", "non-causal", or causal conclusions needing other methods), for
every audience.

What it does not catch: a causal claim in other words ("rain brings dengue"), a
negation that does not apply to the cause ("rainfall causes outbreaks, not cases"), or
a not-causal sentence that negates something else. Sentence-level negation keeps the
check from failing a correct reply; the eval harness judges the wording.
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation, text_fields
from chap_llm.check.xai.text import NEGATION, sentences

_CAUSE = re.compile(r"\bcaus(?:e|es|ed|ing|al|ally|ality|ation)\b", re.IGNORECASE)
# Contrasts and "non-causal" deny a cause just as "not" does.
_CONTRAST = re.compile(
    r"\brather than\b|\binstead of\b|\bas opposed to\b|\bdifferent from\b|\bdiffers from\b|\bunlike\b|"
    r"\bnot the same as\b|\bnothing\b|\bnon-?\s*caus",
    re.IGNORECASE,
)
# A sentence about causal methods denies a cause here: "causal conclusions need other methods".
_CAUSAL_METHODS = re.compile(
    r"\bcausal(?:ity)?\s+(?:conclusions?|claims?|inference|analysis|questions?|stud(?:y|ies)|evidence)\b"
    r"(?=[^.]*\b(?:needs?|requires?|other|separate|further|different)\b)",
    re.IGNORECASE,
)
_LINK = re.compile(
    r"\b(?:because of|due to|leads? to|led to|leading to|results? in|resulted in|resulting in|"
    r"triggers?|triggered|responsible for)\b",
    re.IGNORECASE,
)
_WORLD = re.compile(
    r"\b(?:outbreaks?|transmission|disease|dengue|malaria|mosquito(?:es)?|infections?|epidemics?)\b",
    re.IGNORECASE,
)
_ABOUT_THE_MODEL = re.compile(r"\b(?:model|forecasts?|predictions?|explanation)\b", re.IGNORECASE)


def _negated(sentence: str) -> bool:
    return bool(NEGATION.search(sentence) or _CONTRAST.search(sentence) or _CAUSAL_METHODS.search(sentence))


def check_causal(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        for sentence in sentences(text):
            if _negated(sentence):
                continue
            world_claim = _LINK.search(sentence) and _WORLD.search(sentence) and not _ABOUT_THE_MODEL.search(sentence)
            if _CAUSE.search(sentence) or world_claim:
                problems.append(f"{where}: a sentence makes a causal claim; the explanation shows only what the model relied on.")
                break
    return problems


def check_not_causal_stated(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        if any(_CAUSE.search(s) and _negated(s) for s in sentences(text)):
            return []
    return ["The reply does not say that this shows what the model relied on, not what causes outbreaks."]
