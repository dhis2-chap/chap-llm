"""Output check, XAI step "certainty": the reply says how sure we can be, and does not contradict it.

What each audience's prompt asks for, and so what is required:

| Required                                            | epidemiologist | district health officer | decision maker |
| --------------------------------------------------- | -------------- | ----------------------- | -------------- |
| the number of runs (``n_seeds``), as a digit or word | yes            | yes                     | no             |
| the R² (``surrogate_fit.r2``), when the facts have it | yes            | no (not in its facts)   | no             |
| a word for a partial explanation, when the fit is weak | yes          | yes                     | no (a caveat)  |

The decision maker's reply is a short summary, and code adds the ``weak_surrogate_fit``
caveat, so for that audience nothing is required here.

For every audience the reply must not contradict the fit: no "good fit" or "close fit"
when it is weak, no "weak fit" or "poor fit" when it is good (a negated sentence, "not
a good fit", is fine).

What it does not catch: a fit described in other words ("the summary matched well"),
or the number of runs used for something else.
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
        spelled = _SPELLED.get(n_seeds)
        said = Decimal(n_seeds) in numbers or (
            spelled is not None and any(re.search(rf"\b{spelled}\b", t, re.IGNORECASE) for t in texts)
        )
        if not said:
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
