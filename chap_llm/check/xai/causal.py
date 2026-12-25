"""Output check, XAI step "causal": reliance, never cause.

LIME shows what the model relied on for one forecast. It does not show what causes
outbreaks. The prompt asks the reply to say so in one sentence, and never to say that
an input causes or leads to outbreaks. That sentence is not required here: the
``not_causal`` caveat, written by code, is attached to every accepted reply.

``check_causal`` reports only the shape of a claim, never a sentence that merely talks
about causation ("inferring causation from these weights is invalid", "causal conclusions
need other methods"): there are endless ways to deny or hedge a cause, so the check
looks for the claim, not for the denial. A claim is a sentence about the world, not the
model, the forecast, the explanation or the fit ("causing a higher forecast", "due to the
weak fit" are about the model), that
- uses a cause verb with a subject ("rainfall causes outbreaks", "low temperature caused
  fewer cases"; not "what causes outbreaks", "the causes of dengue" or "possible causes of
  outbreaks need separate study"), calls something a
  cause ("rainfall is a cause of outbreaks"), or gives it a causal effect ("rainfall has a
  causal effect on dengue", "is causally linked to");
- links something to the disease in the world ("because of", "due to", "leads to",
  "results in", "triggers", "is responsible for"; not after "what" or "which"), next to "outbreaks", "transmission",
  "dengue", ...), with no negation and no word about the model, the forecast or its
  signal ("an outbreak signal is less likely to be triggered" is about the signal):
  "because of rainfall, outbreaks are less likely". "The model's forecast of dengue is
  lower due to rainfall" is about the model, so it is left to the prompt.

A sentence with no word about the model is judged whole, as above. Every sentence is
also judged per part: "rainfall causes outbreaks in Bokeo, and temperature pushed the
forecast down" holds a claim about the world next to one about the forecast. It is split
at ";", at a joining word after a comma (", and", ", but", ", so", ", then", ...), at
"while", "whereas", "although" and "though", and at a comma before "causing", "which",
... A bare "and", "so" or "but" is not a split: it joins lists and phrases too ("because
of past outbreaks and rainfall, the forecast is high"). Each part is then judged on its own:
- a part with a word about the model or the forecast is not a claim ("causing a higher
  forecast");
- after a part about the model, a part that points back to the forecast ("the rise", "the
  drop", "a larger share", "it to fall", "caused mainly by ...") and does not name the
  disease ("outbreaks", "dengue", ...) speaks about the forecast too: "rainfall raised the
  forecast, but cases in 2009-04 to 2010-12 caused most of the rise";
- any other part is judged as if it stood alone: "rainfall raised the forecast, causing
  outbreaks", "..., and rainfall causes illness" are claims.

Either way, a sentence with a negation, a contrast ("rather than", "as opposed to",
"unlike", "nothing", "non-causal") or a hedge (``text.HEDGE``: "would", "whether",
"if", "unwarranted", ...) is skipped.

Known false failures (correct replies still rejected; left to the eval run on real replies,
pinned in ``KNOWN_FALSE_FAILURES`` in ``tests/check/xai/test_steps.py``):
- a word between "what" and "causes": "what actually causes outbreaks is a separate
  question" reads as a claim.
- a later part that stands for the forecast with "this", "that" or "it": "the forecast
  went down, and this was due to few outbreaks in past years" reads as a claim. Such a
  word may as well stand for an input, and letting a wrong reply through is worse.
- a part that points back to the forecast and names the disease: "rainfall raised the
  forecast, but recent dengue cases caused most of the rise".
- a part that points back to the forecast before the forecast is named: "rainfall caused
  most of the rise, and the forecast went up" (only later parts look back).
- a word for the forecast that is not in the list of model words, next to the disease:
  "..., and in turn led to a higher dengue estimate" ("estimate" is not a model word).
- pointing back with a word not in the list: "..., and lower rainfall caused this",
  "..., and rainfall caused the remaining drop".

What it does not catch: a causal claim in other words ("rain brings dengue", "rainfall
drives dengue": "drives" is left out, since it is the word for the main drivers), a
negation or hedge that does not apply to the cause ("rainfall causes outbreaks, not
cases"), a claim joined without a comma ("rainfall raised the forecast and rainfall causes
outbreaks"), and a claim in a part that points back to the forecast but names the disease
in words not in the list ("..., and flooding caused a larger share of fever cases", "...,
and illness caused by rainfall rose", "..., and the drop caused fewer cases"). Skipping
such sentences keeps the check from failing a correct reply; the eval
harness judges the wording.
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation, text_fields
from chap_llm.check.xai.text import HEDGE, NEGATION, sentences

# The shape of a causal claim: a cause verb with a subject (not "what causes", "the causes
# of"), "is a cause of", or a causal effect given to something.
_CLAIM = re.compile(
    r"(?<!\bwhat )(?<!\bwhich )(?<!\bthe )(?<!\bits )(?<!\btheir )(?<!\bany )(?<!\bof )"
    r"(?<!\bthese )(?<!\bother )(?<!\bpossible )(?<!\bunderlying )"
    r"\b(?:causes|caused|causing)\b(?!\s+of\b)"
    r"|\b(?:is|are|was|were)\s+(?:a|the|one)\s+(?:\w+\s+)?cause\s+of\b"
    r"|\b(?:has|have|had)\s+(?:a\s+|an\s+)?(?:\w+\s+)?causal\s+(?:effect|impact|role|link|influence)"
    r"|\bcausally\s+(?:linked|related|connected|tied|drives?|drove|affects?|affected)\b",
    re.IGNORECASE,
)
# Contrasts and "non-causal" deny a cause just as "not" does.
_CONTRAST = re.compile(
    r"\brather than\b|\binstead of\b|\bas opposed to\b|\bdifferent from\b|\bdiffers from\b|\bunlike\b|"
    r"\bnot the same as\b|\bnothing\b|\bnon-?\s*caus",
    re.IGNORECASE,
)
# Not after "what" or "which": "what leads to outbreaks" is a question, not a claim. Not
# "drives": it is the word for the model's main drivers ("rainfall drove the forecast down").
_LINK = re.compile(
    r"(?<!\bwhat )(?<!\bwhich )\b(?:because of|due to|leads? to|led to|leading to|results? in|resulted in|resulting in|"
    r"triggers?|triggered|responsible for)\b",
    re.IGNORECASE,
)
_WORLD = re.compile(
    r"\b(?:outbreaks?|transmission|disease|dengue|malaria|mosquito(?:es)?|infections?|epidemics?)\b",
    re.IGNORECASE,
)
_ABOUT_THE_MODEL = re.compile(
    r"\b(?:models?|forecasts?|predictions?|predicted|explanations?|signals?|alerts?|fit|runs?|summary|weights?|"
    r"lime|methods?|surrogate|perturbations?|attributions?|misattribut\w*)\b",
    re.IGNORECASE,
)


# Where a sentence splits into statements: ";", a joining word after a comma, "while",
# "whereas", "although", "though" anywhere, and a comma before a
# clause with no subject of its own ("causing ...", "which ..."), which keeps its first word.
_PART_SPLIT = re.compile(
    r";|,\s*(?:and|but|so|yet|then|while|whilst|whereas|although|though)\b"
    r"|\b(?:while|whilst|whereas|although|though)\b"
    r"|,\s*(?=(?:causing|caused|leading|led|resulting|triggering|which|who|thereby|thus|hence)\b)",
    re.IGNORECASE,
)
# "which" at the start of a part joins it to the part before; it does not ask a question
# ("..., which leads to outbreaks"), so it is dropped before _CLAIM and _LINK look.
_RELATIVE = re.compile(r"^\s*(?:which|who)\b", re.IGNORECASE)
# A part that points back to the forecast: "most of the rise" (not "the rise in dengue"),
# "a larger share", "it to fall", "caused mainly by rainfall".
_BACK_TO_THE_FORECAST = re.compile(
    r"\b(?:the|this|that)\s+(?:rise|increase|drop|fall|decrease|decline|change|shift|difference|jump)\b"
    r"(?!\s+(?:in|of)\b)"
    r"|\b(?:a|the)\s+(?:larger|smaller|bigger|greater|major|main)\s+share\b"
    r"|\bmost of it\b"
    r"|\bit\s+to\s+(?:rise|fall|drop|go|increase|decrease|grow|shrink)\b"
    r"|^\s*(?:\w+\s+){0,2}caused\s+(?:\w+\s+)?by\b",
    re.IGNORECASE,
)


def _parts(sentence: str) -> list[str]:
    """The statements in a sentence (see the module docstring)."""
    return [_RELATIVE.sub("", part) for part in _PART_SPLIT.split(sentence) if part.strip()]


def _negated(sentence: str) -> bool:
    return bool(NEGATION.search(sentence) or _CONTRAST.search(sentence) or HEDGE.search(sentence))


def check_causal(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        for sentence in sentences(text):
            if _negated(sentence):
                continue
            if _sentence_claims_a_cause(sentence):
                problems.append(f"{where}: a sentence makes a causal claim; the explanation shows only what the model relied on.")
                break
    return problems


def _sentence_claims_a_cause(sentence: str) -> bool:
    if not _ABOUT_THE_MODEL.search(sentence) and _claim_shape(sentence):
        return True
    after_model = False
    for part in _parts(sentence):
        if _ABOUT_THE_MODEL.search(part):
            after_model = True
        elif after_model and _BACK_TO_THE_FORECAST.search(part) and not _WORLD.search(part):
            continue
        elif _claim_shape(part):
            return True
    return False


def _claim_shape(text: str) -> bool:
    return bool(_CLAIM.search(text) or (_LINK.search(text) and _WORLD.search(text)))
