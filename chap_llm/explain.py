"""One call from facts to a checked explanation: prompt -> LLM -> output check.

The caller builds the facts (adapter, then facts layer) and chooses the LLM client, so
this module stays free of data loading and of any provider.
"""

from __future__ import annotations

from typing import Any

from chap_llm.check import check_reply
from chap_llm.contracts.audience import validate_audience
from chap_llm.contracts.response import ExplanationResponse
from chap_llm.contracts.result_type import validate_result_type
from chap_llm.llm.client import LLMClient, LLMError
from chap_llm.prompt import build_prompt


def explain(facts: dict[str, Any], audience: str, client: LLMClient, *, result_type: str = "evaluation") -> ExplanationResponse:
    """Explain ``facts`` for ``audience`` with ``client`` and check the reply.

    Returns an ExplanationResponse with status "ok" (summary, sections and the code-written
    caveats in ``explanation``), "failed" (the output check found problems, listed in
    ``problems``; no explanation is returned) or "llm_error" (no usable reply).
    A bad audience, result type or facts raise ValueError before the LLM is called.
    """
    aud = validate_audience(audience)
    rt = validate_result_type(result_type)
    system, user = build_prompt(facts, aud, result_type=rt)  # validates the facts against both

    common = dict(audience=aud, result_type=rt, source_facts=facts)
    try:
        reply = client.complete(system, user)
    except LLMError as error:
        return ExplanationResponse(**common, status="llm_error", problems=[f"No usable reply from the LLM: {type(error).__name__}."])

    checked = check_reply(reply, aud, facts, result_type=rt)
    if checked.status != "ok":
        return ExplanationResponse(**common, status="failed", problems=checked.problems, failed_steps=checked.failed_steps)
    explanation = checked.explanation.model_dump() | {"caveats": [caveat.model_dump() for caveat in checked.caveats]}
    return ExplanationResponse(**common, status="ok", explanation=explanation)
