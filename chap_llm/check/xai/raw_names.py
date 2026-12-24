"""Output check, XAI step "raw_names": no chap-core feature names and no weights.

The facts give every input in plain words ("cases in 2009-04 to 2010-12") and never a
coefficient: its size is on a log scale, so no explanation states it. A reply that
still writes chap-core's names or a weight has made them up or guessed them.

It reports a field that has
- a chap-core feature name with a segment: ``disease_cases_lag_0``, ``rainfall_fut_2``;
- a segment or future period written as a code: "lag 0", "lag_3", "lag-3", "fut 2";
- a signed decimal, the way a weight is written ("-3.31", "+0.85", "−0.40"), unless it
  is the R² in the facts (an R² can be below 0);
- a weight or coefficient given as a decimal ("a coefficient of 0.4", "weight 2.6").

Other snake_case names (``mean_temperature``) are caught by the shared statuses step,
since the facts have none of chap-core's input names. Unsigned numbers that are not in
the facts are caught by the numbers step.

A name the facts give is never a code, even when its column ends in one ("rainfall
lag1" for the column ``rainfall_lag1``, which chap-core treats as a whole input).

What it does not catch: a weight written in words ("about three"), or "lag" used in
a sentence without a number ("the lagged cases").
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from chap_llm.check.parse import Explanation, text_fields
from chap_llm.check.xai.text import input_names, without_names

_FEATURE_NAME = re.compile(r"\b\w+_(?:lag|fut)_\d+\b", re.IGNORECASE)
_SEGMENT_CODE = re.compile(r"\b(?:lag|fut)[\s_-]?\d+\b", re.IGNORECASE)
_SIGNED = re.compile(r"(?<![\w.])[+\-−–](\d*\.\d+|\d+\.\d*)\b")
# "a coefficient of 0.4", "weight: 2.6", "weights were about 0.2". A decimal is needed,
# so "the weights in all 5 runs" is not read as a weight.
_WEIGHT_NUMBER = re.compile(
    r"\b(?:coefficients?|weights?)\s*(?:of|is|was|were|=|:)?\s*(?:about|around|roughly|near)?\s*[+\-−–]?\d*\.\d+",
    re.IGNORECASE,
)


def check_raw_names(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    fit = facts.get("surrogate_fit")
    r2 = fit.get("r2") if isinstance(fit, dict) else None
    allowed_signed = {Decimal(str(abs(r2)))} if isinstance(r2, (int, float)) and not isinstance(r2, bool) and r2 < 0 else set()
    # an input column that itself ends in a code ("rainfall_lag1" is the facts' "rainfall
    # lag1"): its facts name is not a chap-core code
    coded_names = [name for name in input_names(facts) if _SEGMENT_CODE.search(name)]
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if _FEATURE_NAME.search(text) or _SEGMENT_CODE.search(without_names(text, coded_names)):
            problems.append(f"{where}: an input is written as a chap-core feature name or code; use the name in the facts.")
        signed = [Decimal(m.group(1)) for m in _SIGNED.finditer(text)]
        if any(value not in allowed_signed for value in signed) or _WEIGHT_NUMBER.search(text):
            problems.append(f"{where}: a weight or coefficient is given; state only the direction.")
    return problems
