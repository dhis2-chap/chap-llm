"""What every LLM endpoint returns (see "Response contract" in ARCHITECTURE.md).

Model only: nothing builds it yet.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel

from chap_llm.contracts.audience import Audience
from chap_llm.contracts.result_type import ResultType


class ExplanationResponse(BaseModel):
    audience: Audience
    result_type: ResultType
    explanation: dict[str, Any]  # summary and sections from the LLM, caveats from code
    chart_data: Optional[dict[str, Any]] = None  # for the frontend to render
    source_facts: dict[str, Any]  # the facts given to the LLM, for audit and the output check
