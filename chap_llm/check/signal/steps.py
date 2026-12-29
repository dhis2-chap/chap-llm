"""The check steps for a signal reply, after the parse step."""

from __future__ import annotations

from typing import Any

from chap_llm.check.names import check_names
from chap_llm.check.parse import Explanation
from chap_llm.check.signal.additions import check_additions
from chap_llm.check.signal.caveats import check_caveats
from chap_llm.check.signal.certainty import check_certainty
from chap_llm.check.signal.margin import check_margin
from chap_llm.check.signal.numbers import check_numbers
from chap_llm.check.signal.period import check_place_and_period
from chap_llm.check.signal.raised import check_signal
from chap_llm.check.signal.threshold_rule import check_threshold_rule
from chap_llm.check.statuses import check_statuses
from chap_llm.facts.caveats import facts_for_llm


def signal_check_steps(explanation: Explanation, facts: dict[str, Any], audience: str) -> dict[str, list[str]]:
    """Step name -> problems found, in check order. All steps run, so the reader sees every problem.

      numbers:          every number is in the facts and in its own role (the chance and the
                        chance needed not swapped, the years used and requested not swapped)
      statuses:         every snake_case word is in the facts the LLM was given (shared step)
      names:            no invented place name (shared step)
      place_and_period: the place and period in the facts are named, and no other
      signal:           says that a signal was raised, that none was, or that it was not judged,
                        as in the facts; no wrong level
      margin:           the right side of the chance needed, and no wrong word for how close
      certainty:        no outbreak stated as a fact, no place called safe
      threshold_rule:   the right method, and the years used (not required from the decision
                        maker reply: code states them)
      additions:        no invented cause, no advice, no copied instruction and no code word
      caveats:          nothing that contradicts a caveat code adds to the reply
    """
    # The LLM never saw the code-only caveats, so their codes are not allowed in the text.
    seen = facts_for_llm(facts)
    return {
        "numbers": check_numbers(explanation, seen),
        "statuses": check_statuses(explanation, seen),
        # the shared step reads places from evaluation's ``locations``
        "names": check_names(explanation, {**seen, "locations": [{"location": seen["forecast"]["location"]}]}),
        "place_and_period": check_place_and_period(explanation, seen),
        "signal": check_signal(explanation, seen),
        "margin": check_margin(explanation, seen),
        "certainty": check_certainty(explanation, seen),
        "threshold_rule": check_threshold_rule(explanation, seen, audience),
        "additions": check_additions(explanation, seen),
        "caveats": check_caveats(explanation, seen),
    }
