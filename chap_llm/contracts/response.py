"""What every LLM endpoint returns (see "Response contract" in ARCHITECTURE.md).

Model only: nothing builds it yet.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel

from chap_llm.contracts.audience import Audience
from chap_llm.contracts.result_type import ResultType


class ExplanationResponse(BaseModel):
    # 0.1: caveats are a list of {code, text} written by code (they were one string from the LLM).
    schema_version: Literal["0.1"] = "0.1"
    audience: Audience
    result_type: ResultType
    explanation: dict[str, Any]  # summary and sections from the LLM, caveats from code
    chart_data: Optional[dict[str, Any]] = None  # for the frontend to render
    source_facts: dict[str, Any]  # the facts given to the LLM, for audit and the output check
