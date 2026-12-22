"""The check steps for an XAI (LIME) reply, after the parse step."""

from __future__ import annotations

from typing import Any

from chap_llm.check.evaluation.numbers import check_numbers
from chap_llm.check.names import check_names
from chap_llm.check.parse import Explanation
from chap_llm.check.statuses import check_statuses
from chap_llm.check.xai.causal import check_causal, check_not_causal_stated
from chap_llm.check.xai.certainty import check_certainty
from chap_llm.check.xai.drivers import check_directions, check_drivers
from chap_llm.check.xai.raw_names import check_raw_names


def xai_check_steps(explanation: Explanation, facts: dict[str, Any], audience: str) -> dict[str, list[str]]:
    """Step name -> problems found, in check order. All steps run, so the reader sees every problem.

      numbers:           every number in the text is in the facts (r2, n_seeds, n_unreliable,
                         horizon, the years and months in a driver's period). The evaluation
                         step is reused: it reads no evaluation field when the facts have none.
      raw_names:         no chap-core feature name ("disease_cases_lag_0", "lag 3") and no weight
      statuses:          every snake_case word is in the facts (catches "mean_temperature")
      names:             no capitalised place-like word that is not in the facts
      drivers:           every main driver is named; no input outside the facts gets a direction;
                         only the first driver is called the largest; with none, the reply says so
      directions:        no main driver with the opposite direction, no direction for an input
                         the facts call not reliable
      causal:            no claim that an input causes outbreaks
      not_causal_stated: the reply says this is what the model relied on, not what causes outbreaks
      certainty:         the runs, the R² (epidemiologist) and a weak fit are stated per audience,
                         and no description of the fit contradicts it
    """
    return {
        "numbers": check_numbers(explanation, facts),
        "raw_names": check_raw_names(explanation, facts),
        "statuses": check_statuses(explanation, facts),
        "names": check_names(explanation, facts),
        "drivers": check_drivers(explanation, facts),
        "directions": check_directions(explanation, facts),
        "causal": check_causal(explanation, facts),
        "not_causal_stated": check_not_causal_stated(explanation, facts),
        "certainty": check_certainty(explanation, facts, audience),
    }
