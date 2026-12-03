"""The output check: runs the check steps and reports every problem found."""

from __future__ import annotations

from typing import Any

from chap_llm.check.caveats import check_caveats
from chap_llm.check.counts import check_counts
from chap_llm.check.numbers import check_numbers
from chap_llm.check.parse import CheckResult, parse_reply
from chap_llm.check.policy import check_policy
from chap_llm.check.statuses import check_statuses


def check_reply(reply: str, audience: str, facts: dict[str, Any] | None = None) -> CheckResult:
    """Check an LLM reply.

    Step 1 (always): valid JSON in the agreed shape. If this fails, nothing else runs.
    Steps 2-6 (when ``facts`` is given), all run so the reader sees every problem at once:
      2. every number in the text is in the facts
      3. outbreak counts (tp, fp, fn, tn) are used with the right label
      4. every snake_case status or code word is in the facts
      5. every caveat code in the facts is mentioned in the caveats text
      6. the threshold strategy, and the baseline years when fewer were used, are stated
    """
    result = parse_reply(reply, audience)
    if result.status == "failed" or facts is None:
        return result

    explanation = result.explanation
    problems = (
        check_numbers(explanation, facts)
        + check_counts(explanation, facts)
        + check_statuses(explanation, facts)
        + check_caveats(explanation, facts)
        + check_policy(explanation, facts)
    )
    if problems:
        return CheckResult(status="failed", problems=problems, raw_reply=reply)
    return result
