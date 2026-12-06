"""Output check, step 3: outbreak counts must be used with the right label.

The number check only asks "is this number somewhere in the facts?". That lets
through a real number used wrongly, for example "1 false alarm" when the facts say
fp = 0 and fn = 1 (the one outbreak was missed, nothing was falsely alarmed).

This check finds a count next to a label we know and compares it with the facts:

    "5 true positives"   "1 false alarm"   "1 missed outbreak"   "tp 5, fp 0, fn 1, tn 0"

What it does not catch: a count in a sentence where the label is not right next to
the number ("it missed the outbreak in Bokeo, one case"), or numbers in words.
It only reports what it can read with certainty, so it never guesses.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from chap_llm.check.numbers import text_fields
from chap_llm.check.parse import Explanation

# Written-out labels: the number comes right before them ("1 false alarm").
_PHRASES = {
    "tp": r"true positives?",
    "fp": r"false positives?|false alarms?",
    "fn": r"false negatives?|missed",
    "tn": r"true negatives?",
}

# A count may have thousands separators ("1,234"), as the number check allows.
_COUNT = r"\d{1,3}(?:,\d{3})+|\d+"

_NUMBER_BEFORE_PHRASE = re.compile(
    r"(?<![\w.])(" + _COUNT + r")\s+(" + "|".join(f"(?P<{key}>{words})" for key, words in _PHRASES.items()) + r")\b",
    re.IGNORECASE,
)

# The short codes: the number comes right after them ("fp 0", "fp: 0", "fp=0").
_CODE_THEN_NUMBER = re.compile(r"\b(tp|fp|fn|tn)\b\s*[:=]?\s*(" + _COUNT + r")(?!\w|\.\d)", re.IGNORECASE)


def check_counts(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per count that is used with a label the facts contradict."""
    counts = (facts.get("outbreak_detection") or {}).get("counts") or {}
    problems: list[str] = []
    for where, text in text_fields(explanation):
        for key, number, label in _counts_in_text(text):
            actual = counts.get(key)
            if actual is None or Decimal(number.replace(",", "")) == Decimal(str(actual)):
                continue
            problems.append(f"{where}: {label} is given as {number}, but the facts say {key} = {actual}.")
    return problems


def _counts_in_text(text: str):
    """Yield (fact key, number, label as a short description) for each labelled count."""
    for match in _NUMBER_BEFORE_PHRASE.finditer(text):
        key = next(k for k in _PHRASES if match.group(k))
        yield key, match.group(1), f"'{match.group(2).lower()}'"
    for match in _CODE_THEN_NUMBER.finditer(text):
        key = match.group(1).lower()
        yield key, match.group(2), f"'{key}'"
