"""The output check: runs the check steps and reports every problem found."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from chap_llm.check.evaluation.steps import evaluation_check_steps
from chap_llm.check.parse import CheckResult, Explanation, parse_reply
from chap_llm.check.signal.steps import signal_check_steps
from chap_llm.check.xai.steps import xai_check_steps
from chap_llm.contracts.result_type import ResultType, for_result_type
from chap_llm.facts.caveats import all_caveat_codes, build_caveats

CheckSteps = Callable[[Explanation, dict[str, Any], str], dict[str, list[str]]]

# Result type -> its check steps (after the parse step). A result type with no entry is not built yet.
CHECK_STEPS: dict[ResultType, CheckSteps] = {
    "evaluation": evaluation_check_steps,
    "xai": xai_check_steps,
    "signal": signal_check_steps,
}


def check_reply(reply: str, audience: str, facts: dict[str, Any], *, result_type: str = "evaluation") -> CheckResult:
    """Check an LLM reply.

    Step 1 (always): valid JSON in the agreed shape. If this fails, nothing else runs.
    Then the check steps for the result type (``facts`` is required, so none is skipped),
    all run so the reader sees every problem at once. For evaluation: numbers, counts,
    statuses, names, policy and baseline (see ``chap_llm/check/evaluation/steps.py``); for xai, see
    ``chap_llm/check/xai/steps.py``; for signal, see ``chap_llm/check/signal/steps.py``.
    The reply has no caveats: code writes them. When the reply is ok, the caveats for the
    codes in ``facts["caveats"]`` and ``facts["caveats_code_only"]`` (in the audience's
    wording) are attached to the result.
    Bad caveat codes in the facts are a bug and raise ValueError, whatever the reply is.
    A result type that is not built yet raises NotImplementedError. Facts that name a
    different result type raise ValueError, as in ``build_prompt``.

    Known gap: for the decision maker, nothing checks that the reply leaves the signal
    policy out. A reply that states it differently from the code-written sentence can
    pass if its numbers are in the facts (for example "a 5-year baseline").
    """
    run_steps = for_result_type(CHECK_STEPS, result_type, "check steps")
    if "result_type" in facts and facts["result_type"] != result_type:
        raise ValueError(f"Expected {result_type} facts, got {facts['result_type']!r}.")
    caveats = build_caveats(all_caveat_codes(facts, result_type), audience, facts, result_type=result_type)

    result = parse_reply(reply, audience, result_type=result_type)
    if result.status == "failed":
        return result

    steps = run_steps(result.explanation, facts, audience)
    problems = [problem for found in steps.values() for problem in found]
    if problems:
        failed_steps = [step for step, found in steps.items() if found]
        return CheckResult(status="failed", problems=problems, failed_steps=failed_steps, raw_reply=reply)
    return result.model_copy(update={"caveats": caveats})
