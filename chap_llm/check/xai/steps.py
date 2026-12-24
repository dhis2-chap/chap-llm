"""The check steps for an XAI (LIME) reply, after the parse step."""

from __future__ import annotations

import re
from typing import Any, Optional

from chap_llm.check.evaluation.numbers import check_numbers
from chap_llm.check.names import check_names
from chap_llm.check.parse import Explanation
from chap_llm.check.statuses import check_statuses
from chap_llm.check.xai.causal import check_causal
from chap_llm.check.xai.certainty import check_certainty
from chap_llm.check.xai.drivers import check_directions, check_drivers
from chap_llm.check.xai.raw_names import check_raw_names


def xai_check_steps(explanation: Explanation, facts: dict[str, Any], audience: str) -> dict[str, list[str]]:
    """Step name -> problems found, in check order. All steps run, so the reader sees every problem.

      numbers:           every number in the text is in the facts (r2, n_seeds, n_unreliable_inputs, n_unreliable,
                         horizon, the years and months in a driver's period). The evaluation
                         step is reused: it reads no evaluation field when the facts have none.
      raw_names:         no chap-core feature name ("disease_cases_lag_0", "lag 3") and no weight
      statuses:          every snake_case word is in the facts (catches "mean_temperature")
      names:             no capitalised place-like word that is not in the facts
      drivers:           every main driver is named; no input outside the facts gets a direction;
                         only the first driver is called the largest
      directions:        no main driver with the opposite direction, no direction for an input
                         the facts call not reliable
      causal:            no claim that an input causes outbreaks
      certainty:         the R² is given (epidemiologist), and no description of the fit contradicts it

    What the caveats written by code always say (not causal, a weak fit, no main driver,
    too few runs) is not required from the reply: see ``certainty.py``.
    """
    return {
        "numbers": check_numbers(_r2_symbol_unified(explanation), _with_unsigned_r2(facts)),
        "raw_names": check_raw_names(explanation, facts),
        "statuses": check_statuses(explanation, facts),
        "names": check_names(explanation, _with_location(facts)),
        "drivers": check_drivers(explanation, facts),
        "directions": check_directions(explanation, facts),
        "causal": check_causal(explanation, facts),
        "certainty": check_certainty(explanation, facts, audience),
    }


# The evaluation steps are reused as they are; these give them what they read from
# evaluation facts, without changing the facts the other steps see.

def _with_unsigned_r2(facts: dict[str, Any]) -> dict[str, Any]:
    """The numbers step reads digits without their sign, so a negative R² (-0.05) is read
    as 0.05: allow that too, as the certainty and raw_names steps do."""
    r2 = _r2(facts)
    return facts if r2 is None or r2 >= 0 else {**facts, "_unsigned_r2": abs(r2)}


# "R^2", "R2", "r-squared": the 2 is part of the symbol, not a number
_R2_SYMBOL = re.compile(r"\b[Rr]\s*\^\s*2\b|\b[Rr]2\b|\b[Rr][- ]squared\b")


def _r2_symbol_unified(explanation: Explanation) -> Explanation:
    """The numbers step reads the 2 in "R^2" as a number: write every form as "R²"."""
    def fix(text: str) -> str:
        return _R2_SYMBOL.sub("R²", text)
    return Explanation(summary=fix(explanation.summary),
                       sections=[s.model_copy(update={"heading": fix(s.heading), "body": fix(s.body)})
                                 for s in explanation.sections])


def _with_location(facts: dict[str, Any]) -> dict[str, Any]:
    """The names step knows the places in evaluation facts' ``locations``; the XAI facts
    have one, in ``forecast.location`` ("Northern Bokeo" is then not an invented place)."""
    forecast = facts.get("forecast")
    location = forecast.get("location") if isinstance(forecast, dict) else None
    if not isinstance(location, str):
        return facts
    return {**facts, "locations": [*(facts.get("locations") or []), {"location": location}]}


def _r2(facts: dict[str, Any]) -> Optional[float]:
    fit = facts.get("surrogate_fit")
    r2 = fit.get("r2") if isinstance(fit, dict) else None
    return r2 if isinstance(r2, (int, float)) and not isinstance(r2, bool) else None
