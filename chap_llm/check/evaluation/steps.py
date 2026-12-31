"""The check steps for an evaluation reply, after the parse step."""

from __future__ import annotations

from typing import Any

from chap_llm.check.evaluation.counts import check_counts
from chap_llm.check.evaluation.numbers import check_numbers
from chap_llm.check.evaluation.baseline import check_baseline
from chap_llm.check.evaluation.policy import check_policy
from chap_llm.check.names import check_names
from chap_llm.check.parse import Explanation
from chap_llm.check.statuses import check_statuses
from chap_llm.facts.evaluation.caveats import POLICY_STATED_BY_CODE


def evaluation_check_steps(explanation: Explanation, facts: dict[str, Any], audience: str) -> dict[str, list[str]]:
    """Step name -> problems found, in check order. All steps run, so the reader sees every problem.

      numbers:  every number in the text is in the facts
      counts:   outbreak counts (tp, fp, fn, tn) are used with the right label
      statuses: every snake_case status or code word is in the facts
      names:    no capitalised place-like word that is not in the facts
      policy:   the threshold strategy, and the baseline years when fewer were used, are
                stated (skipped for audiences in POLICY_STATED_BY_CODE: code states it in
                the caveats)
      baseline: every comparison with the baseline model agrees with
                baseline_comparison.status (and there is none without it)
    """
    steps = {
        "numbers": check_numbers(explanation, facts),
        "counts": check_counts(explanation, facts),
        "statuses": check_statuses(explanation, facts),
        "names": check_names(explanation, facts),
    }
    if audience not in POLICY_STATED_BY_CODE:
        steps["policy"] = check_policy(explanation, facts)
    steps["baseline"] = check_baseline(explanation, facts)
    return steps
