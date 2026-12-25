"""What every LLM endpoint returns (see "Response contract" in ARCHITECTURE.md).

Built by ``chap_llm.explain.explain``.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from chap_llm.contracts.audience import Audience
from chap_llm.contracts.result_type import ResultType

# ok: the reply passed the output check, so it can be shown.
# failed: the reply came back but the output check found problems: do not show it.
# llm_error: no usable reply (the server failed, or the reply was empty or cut off).
ExplanationStatus = Literal["ok", "failed", "llm_error"]


class ExplanationResponse(BaseModel):
    # 0.1: caveats are a list of {code, text} written by code (they were one string from the LLM).
    # 0.2: status, problems and failed_steps; explanation is None unless status is "ok".
    schema_version: Literal["0.2"] = "0.2"
    audience: Audience
    result_type: ResultType
    status: ExplanationStatus
    # summary and sections from the LLM, caveats from code. Only when status is "ok":
    # a reply that failed the check is never handed on to be shown.
    explanation: Optional[dict[str, Any]] = None
    problems: list[str] = Field(default_factory=list)  # why it is not ok; never quotes the reply
    failed_steps: list[str] = Field(default_factory=list)  # the check steps that found a problem
    chart_data: Optional[dict[str, Any]] = None  # for the frontend to render
    source_facts: dict[str, Any]  # the facts given to the LLM, for audit and the output check
