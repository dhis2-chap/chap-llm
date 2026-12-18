"""The output check: runs the check steps and reports every problem found."""

from __future__ import annotations

from typing import Any

from chap_llm.check.counts import check_counts
from chap_llm.check.names import check_names
from chap_llm.check.numbers import check_numbers
from chap_llm.check.parse import CheckResult, parse_reply
from chap_llm.check.policy import check_policy
from chap_llm.check.statuses import check_statuses
from chap_llm.facts.caveats import POLICY_STATED_BY_CODE, build_caveats


def check_reply(reply: str, audience: str, facts: dict[str, Any]) -> CheckResult:
    """Check an LLM reply.

    Step 1 (always): valid JSON in the agreed shape. If this fails, nothing else runs.
    Steps 2-6 (``facts`` is required, so none is skipped), all run so the reader sees every problem at once:
      2. every number in the text is in the facts
      3. outbreak counts (tp, fp, fn, tn) are used with the right label
      4. every snake_case status or code word is in the facts
      5. the threshold strategy, and the baseline years when fewer were used, are stated
         (skipped for audiences in POLICY_STATED_BY_CODE: code states it in the caveats)
      6. no capitalised place-like word that is not in the facts
    The reply has no caveats: code writes them. When the reply is ok, the caveats for the
    codes in ``facts["caveats"]`` (in the audience's wording) are attached to the result.
    Bad caveat codes in the facts are a bug and raise ValueError, whatever the reply is.

    Known gap: for the decision maker, nothing checks that the reply leaves the signal
    policy out. A reply that states it differently from the code-written sentence can
    pass if its numbers are in the facts (for example "a 5-year baseline").
    """
    alert_policy = (facts.get("outbreak_detection") or {}).get("alert_policy")
    caveats = build_caveats(facts.get("caveats", []), audience, alert_policy)

    result = parse_reply(reply, audience)
    if result.status == "failed":
        return result

    explanation = result.explanation
    steps = {
        "numbers": check_numbers(explanation, facts),
        "counts": check_counts(explanation, facts),
        "statuses": check_statuses(explanation, facts),
        "names": check_names(explanation, facts),
    }
    if audience not in POLICY_STATED_BY_CODE:
        steps["policy"] = check_policy(explanation, facts)
    problems = [problem for found in steps.values() for problem in found]
    if problems:
        failed_steps = [step for step, found in steps.items() if found]
        return CheckResult(status="failed", problems=problems, failed_steps=failed_steps, raw_reply=reply)
    return result.model_copy(update={"caveats": caveats})
