"""Output check, step 5: the threshold strategy and baseline years must be stated.

The prompt rule (POLICY_RULE in chap_llm/prompt/evaluation/shared.py, not for the decision maker)
is: name the threshold strategy from alert_policy in the facts, and when
baseline_years_used is lower than baseline_years_requested, write both numbers in one
sentence. This checks two things:

1. The strategy from the facts (for example "percentile") appears in the text. An
   underscore may be written as a space ("moving average" for moving_average), because
   the prompt asks for no underscores in the text.
2. When fewer baseline years were used than requested, one sentence that talks about
   the baseline or years contains both numbers ("requested 5 years but only 2 were used").

When the facts have no alert_policy (no outbreak data), nothing is checked.

What it does not catch: a strategy named in a sentence that says something wrong
about it. The number check already makes sure the numbers themselves are real.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from chap_llm.check.evaluation.numbers import numbers_in_text
from chap_llm.check.parse import Explanation, text_fields

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_ABOUT_BASELINE = re.compile(r"baseline|years?", re.IGNORECASE)


def check_policy(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return a problem for each part of the signal policy (alert_policy) the text leaves out."""
    detection = facts.get("outbreak_detection")
    policy = detection.get("alert_policy") if isinstance(detection, dict) else None
    if not policy or not isinstance(policy, dict):
        return []
    texts = [text for _, text in text_fields(explanation)]
    problems: list[str] = []

    strategy = policy.get("strategy")
    if strategy and not any(_names_strategy(text, strategy) for text in texts):
        problems.append(f"The text does not state the threshold strategy ('{strategy}') from the facts.")

    requested = policy.get("baseline_years_requested")
    used = policy.get("baseline_years_used")
    if requested is not None and used is not None and used < requested:
        if not any(_has_both_years(sentence, requested, used) for text in texts for sentence in _sentences(text)):
            problems.append(
                f"The text does not say that only {used} baseline years were used "
                f"of the {requested} requested (both numbers in one sentence about the baseline)."
            )
    return problems


def _names_strategy(text: str, strategy: str) -> bool:
    text = text.lower()
    return strategy.lower() in text or strategy.lower().replace("_", " ") in text


def _sentences(text: str) -> list[str]:
    return _SENTENCE_END.split(text)


def _has_both_years(sentence: str, requested: int, used: int) -> bool:
    if not _ABOUT_BASELINE.search(sentence):
        return False
    numbers = {value for value, _ in numbers_in_text(sentence)}
    return Decimal(requested) in numbers and Decimal(used) in numbers
