"""Output check, XAI step "certainty": the reply says how sure we can be, and does not contradict it.

What each audience's prompt asks for, and so what is required:

| Required                                            | epidemiologist | district health officer | decision maker |
| --------------------------------------------------- | -------------- | ----------------------- | -------------- |
| the number of runs (``n_seeds``), as a digit or word next to "runs" | yes | yes             | no             |
| the R² (``surrogate_fit.r2``), when the facts have it | yes            | no (not in its facts)   | no             |
| a word for a partial explanation, when the fit is weak | yes          | yes                     | no (a caveat)  |

The decision maker's reply is a short summary, and code adds the ``weak_surrogate_fit``
caveat, so for that audience nothing is required here.

For every audience the reply must not contradict the fit: no "good fit" or "close fit"
when it is weak, no "weak fit" or "poor fit" when it is good (a negated sentence, "not
a good fit", is fine).

The number of runs counts only next to a word for runs ("5 runs", "five repeated runs",
"run 5 times"; with one run also "once" or "a single run"), so the same number elsewhere
(a month in a period, the count of other inputs) does not count.

What it does not catch: a fit described in other words ("the summary matched well").
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from chap_llm.check.evaluation.numbers import numbers_in_text
from chap_llm.check.parse import Explanation, text_fields
from chap_llm.check.xai.text import NEGATION, sentences

_SPELLED = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
    9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 15: "fifteen", 20: "twenty",
}
_PARTIAL = re.compile(r"\b(?:weak|weakly|partial|partially|partly|incomplete|limited|poor|poorly|only part)\b", re.IGNORECASE)
_GOOD_FIT = re.compile(r"\b(?:good|strong|close|excellent|high|tight)\s+(?:fit|match)\b", re.IGNORECASE)
_WEAK_FIT = re.compile(r"\b(?:weak|poor|low|bad|loose)\s+(?:fit|match)\b", re.IGNORECASE)

_RUN_WORDS = r"(?:runs?|seeds?|repetitions?|repeats?|times|draws?)\b"


def _runs_said(n: int) -> re.Pattern[str]:
    """The number of runs, as a digit or word, followed (within two words) by a word for
    runs ("5 random draws"), or joined to it by a hyphen ("a 5-run comparison")."""
    number = rf"(?:{n}|{_SPELLED[n]})" if n in _SPELLED else str(n)
    pattern = rf"(?<![\d.-])\b{number}(?:\b(?:\s+[^\W\d_]+){{0,2}}?\s+|-){_RUN_WORDS}"
    if n == 1:
        pattern += r"|\bonce\b|\bsingle run\b"
    return re.compile(pattern, re.IGNORECASE)


ASKS_FOR_RUNS = {"epidemiologist", "district_health_officer"}
ASKS_FOR_R2 = {"epidemiologist"}
ASKS_FOR_WEAK_FIT = {"epidemiologist", "district_health_officer"}


def check_certainty(explanation: Explanation, facts: dict[str, Any], audience: str) -> list[str]:
    texts = [text for where, text in text_fields(explanation) if not where.endswith(".heading")]
    numbers = {value for text in texts for value, _ in numbers_in_text(text)}
    every_sentence = [s for text in texts for s in sentences(text)]
    fit = facts.get("surrogate_fit") if isinstance(facts.get("surrogate_fit"), dict) else {}
    status = fit.get("status")
    problems: list[str] = []

    n_seeds = facts.get("n_seeds")
    if audience in ASKS_FOR_RUNS and isinstance(n_seeds, int) and not isinstance(n_seeds, bool):
        if not any(_runs_said(n_seeds).search(t) for t in texts):
            problems.append(f"The reply does not say how many runs were compared ({n_seeds}).")

    r2 = fit.get("r2")
    if audience in ASKS_FOR_R2 and isinstance(r2, (int, float)) and not isinstance(r2, bool):
        if Decimal(str(r2)) not in numbers and Decimal(str(abs(r2))) not in numbers:
            problems.append(f"The reply does not give the R² of the fit ({r2}).")

    if audience in ASKS_FOR_WEAK_FIT and status == "weak" and not any(_PARTIAL.search(t) for t in texts):
        problems.append("The fit is weak, and the reply does not say the explanation is only partial.")

    contradicting = _GOOD_FIT if status == "weak" else _WEAK_FIT if status == "good" else None
    if contradicting is not None and any(contradicting.search(s) and not NEGATION.search(s) for s in every_sentence):
        problems.append(f"The reply describes the fit in a way that contradicts the facts (the fit is {status}).")
    return problems
