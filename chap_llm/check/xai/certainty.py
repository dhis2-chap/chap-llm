"""Output check, XAI step "certainty": the reply does not contradict how sure we can be.

The reply must not contradict the fit: no "good fit", "close fit", "the fit is good" or the
prompt's own "the simple summary closely matched what the model did" when it is weak, no
"weak fit", "poor fit" or "the fit is weak" when it is good. A general rule ("when the fit
is weak, ...") is skipped. A negated or hedged sentence ("not a good fit",
"a good fit would be needed to show more", see ``text.HEDGE``) is skipped, and so is a
contrasted fit ("unlike a close fit, this weak fit ...") or one it falls short of ("far
from a good fit").
Only "fit" counts, not "match": "the runs were a close match" is about the runs.

The reply must not misstate how complete the explanation is:
- "partial" (the explanation, the fit or "it" is partial, a partial explanation, it only
  partly captures ...) only with a weak fit: with a good fit nothing makes it partial;
- never "full", "complete", "reliable", "trustworthy" or "accurate" for the explanation itself: the caveats written
  by code always limit it (one forecast, provisional rules). "The drivers are reliable"
  is not about the explanation and is left alone.
A negated, hedged or contrasted sentence is skipped, as above ("not a full explanation",
"a weak fit would have meant the explanation is only partial"); the prompt's own "..., not
what causes outbreaks" does not make a sentence negated (``text.NOT_WHAT_CAUSES``).

For the epidemiologist, the reply must give the R² (``surrogate_fit.r2``), when the facts
have it: a number, so it is found with certainty.

Not required (the rule: the check may miss a problem, never reject a correct reply): the
number of runs, a word for a partial explanation, that it is not causal, and that no input
clearly drove the forecast. The prompts still ask for them, but free text has endless
wordings for them ("one time", "5-run", "unclear which input"). Code states them anyway:
the caveats (``not_causal``, ``weak_surrogate_fit``, ``no_main_driver``, ``single_run``,
``too_few_runs``) are attached to every accepted reply, and the run count is in the
response's ``source_facts.n_seeds`` for the frontend.

Known false failures (correct replies still rejected; left to the eval run on real replies,
pinned in ``KNOWN_FALSE_FAILURES`` in ``tests/check/xai/test_steps.py``):
- the opposite fit word said in general, not of this fit: "a good fit requires an R² near
  1", "rules out a poor fit", "compared with a weak fit in other models";
- "full explanation" or "partial picture" about something else: "the caveats below give
  a full explanation of the limits", "the cases data give only a partial picture".

What it does not catch: a fit described in other words ("the summary matched well"), and
completeness in other words ("tells the whole story", "covers everything").
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from chap_llm.check.evaluation.numbers import numbers_in_text
from chap_llm.check.parse import Explanation, text_fields
from chap_llm.check.xai.text import CONTRAST_PHRASE, HEDGE, NEGATION, NOT_WHAT_CAUSES, sentences

# "a good fit", "the fit is good", and the prompt's own meaning of a good fit ("the simple
# summary closely matched what the model did")
_GOOD_FIT = re.compile(
    r"\b(?:good|strong|close|excellent|high|tight)\s+fit\b"
    r"|\bfit\s+(?:is|was)\s+(?:(?:very|quite|also|so|clearly|still)\s+)?(?:good|strong|excellent)\b"
    r"|\bsummary\s+closely\s+matched\s+what\s+the\s+model\s+did\b",  # not "less closely matched"
    re.IGNORECASE,
)
_WEAK_FIT = re.compile(
    r"\b(?:weak|poor|low|bad|loose)\s+fit\b"
    r"|\bfit\s+(?:is|was)\s+(?:(?:very|quite|also|so|clearly|still)\s+)?(?:weak|poor|bad)\b",
    re.IGNORECASE,
)
# "when the fit is weak, ...": a general rule, not this fit
_WHEN_FIT = re.compile(r"\b(?:when|whenever|once)\b[^,;]*?\bfit\s+(?:is|was)\b", re.IGNORECASE)
# "far from a good fit", "falls short of a good fit": a fit it is not
_SHORT_OF = re.compile(
    r"\b(?:far from|short of|less than|below|anything but)\s+(?:(?:a|an|the)\s+)?\w+\s+fit\b", re.IGNORECASE
)

# "the explanation is only partial", "the fit is partial", "a partial explanation", "only partly captures"
_PARTIAL = re.compile(
    r"\b(?:explanation|fit)\s+(?:is|was)\s+(?:(?:only|therefore|thus|also|still|so)\s+)?partial(?:ly)?\b"
    r"|\b(?:it|this)\s+(?:is|was)\s+(?:(?:only|therefore|thus|also|still|so)\s+)?partial\b"
    r"|\bpartial\s+(?:explanation|picture|view)\b"
    r"|\b(?:explanation|fit)\s+(?:only\s+)?partly\s+(?:captures?|explains?|shows?)\b",
    re.IGNORECASE,
)
# "the explanation is full", "this gives a complete explanation", "the explanation is reliable",
# "based on a good fit, so it is complete" (14b, 2026-12-29: "it" is the explanation);
# not "for a complete explanation of the method, see ...", which is not about this one.
# After "it" or "this" only full or complete: "it is reliable" can be about a driver's direction.
# Not "it is full of caveats".
_WHOLE = re.compile(
    r"\bexplanation\s+(?:is|was)\s+(?:(?:fully|completely|entirely|therefore|thus|also|so)\s+)?"
    r"(?:full|complete|reliable|trustworthy|accurate)\b"
    r"|\b(?:(?:it|this)\s+(?:is|was)|it['’]s)\s+(?:(?:fully|completely|entirely|therefore|thus|also|so)\s+)?"
    r"(?:full(?!\s+of\b)|complete)\b"
    r"|\b(?:is|was|gives?|offers?|provides?)\s+(?:a\s+|the\s+)?(?:full|complete)\s+explanation\b",
    re.IGNORECASE,
)

ASKS_FOR_R2 = {"epidemiologist"}


def check_certainty(explanation: Explanation, facts: dict[str, Any], audience: str) -> list[str]:
    texts = [text for where, text in text_fields(explanation) if not where.endswith(".heading")]
    numbers = {value for text in texts for value, _ in numbers_in_text(text)}
    every_sentence = [s for text in texts for s in sentences(text)]
    fit = facts.get("surrogate_fit") if isinstance(facts.get("surrogate_fit"), dict) else {}
    status = fit.get("status")
    problems: list[str] = []

    r2 = fit.get("r2")
    if audience in ASKS_FOR_R2 and isinstance(r2, (int, float)) and not isinstance(r2, bool):
        if Decimal(str(r2)) not in numbers and Decimal(str(abs(r2))) not in numbers:
            problems.append(f"The reply does not give the R² of the fit ({r2}).")

    contradicting = _GOOD_FIT if status == "weak" else _WEAK_FIT if status == "good" else None
    stated = (_WHEN_FIT.sub(" ", _SHORT_OF.sub(" ", CONTRAST_PHRASE.sub(" ", s)))
              for s in (NOT_WHAT_CAUSES.sub(" ", s) for s in every_sentence)
              if not NEGATION.search(s) and not HEDGE.search(s))
    stated = list(stated)
    if contradicting is not None and any(contradicting.search(s) for s in stated):
        problems.append(f"The reply describes the fit in a way that contradicts the facts (the fit is {status}).")
    if status == "good" and any(_PARTIAL.search(s) for s in stated):
        problems.append("The reply calls the explanation partial, but the fit is good.")
    if any(_WHOLE.search(s) for s in stated):
        problems.append("The reply calls the explanation full, complete or reliable; the caveats always limit it.")
    return problems
