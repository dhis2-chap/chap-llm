"""Builds the (system_prompt, user_prompt) pair for an explanation.

The system prompt holds role, schema and rules and never any facts. The user
prompt holds only the facts dict and never any instructions. Nothing is computed
here.
"""

from __future__ import annotations

import json
from typing import Any

from chap_llm.contracts.audience import validate_audience
from chap_llm.contracts.result_type import validate_result_type
from chap_llm.facts.caveats import validate_caveat_codes
from chap_llm.prompt import (
    evaluation_decision_maker,
    evaluation_district_health_officer,
    evaluation_epidemiologist,
)

# (result type, audience) -> system prompt. A result type with no entries is not built yet.
_SYSTEM_PROMPTS = {
    ("evaluation", "epidemiologist"): evaluation_epidemiologist.SYSTEM_PROMPT,
    ("evaluation", "district_health_officer"): evaluation_district_health_officer.SYSTEM_PROMPT,
    ("evaluation", "decision_maker"): evaluation_decision_maker.SYSTEM_PROMPT,
}


def build_prompt(facts: dict[str, Any], audience: str, *, result_type: str = "evaluation") -> tuple[str, str]:
    aud = validate_audience(audience)
    rt = validate_result_type(result_type)
    if (rt, aud) not in _SYSTEM_PROMPTS:
        raise NotImplementedError(f"The {rt!r} result type is not built yet: it has no prompt for {aud!r}.")
    if facts.get("audience") != aud:
        raise ValueError(
            f"Facts were built for audience {facts.get('audience')!r}, not {aud!r}."
        )
    if facts.get("result_type") != rt:
        raise ValueError(f"Expected {rt} facts, got {facts.get('result_type')!r}.")
    validate_caveat_codes(facts.get("caveats", []), rt)  # a bad code stops the run before the LLM call
    user_prompt = "Facts:\n" + json.dumps(facts, indent=2, ensure_ascii=False)
    return _SYSTEM_PROMPTS[(rt, aud)], user_prompt
