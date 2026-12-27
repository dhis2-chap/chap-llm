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
from chap_llm.facts.caveats import all_caveat_codes, facts_for_llm
from chap_llm.prompt.evaluation import decision_maker, district_health_officer, epidemiologist
from chap_llm.prompt.xai import decision_maker as xai_decision_maker
from chap_llm.prompt.xai import district_health_officer as xai_district_health_officer
from chap_llm.prompt.xai import epidemiologist as xai_epidemiologist

# (result type, audience) -> system prompt. A result type with no entries is not built yet.
SYSTEM_PROMPTS = {
    ("evaluation", "epidemiologist"): epidemiologist.SYSTEM_PROMPT,
    ("evaluation", "district_health_officer"): district_health_officer.SYSTEM_PROMPT,
    ("evaluation", "decision_maker"): decision_maker.SYSTEM_PROMPT,
    ("xai", "epidemiologist"): xai_epidemiologist.SYSTEM_PROMPT,
    ("xai", "district_health_officer"): xai_district_health_officer.SYSTEM_PROMPT,
    ("xai", "decision_maker"): xai_decision_maker.SYSTEM_PROMPT,
}


def build_prompt(facts: dict[str, Any], audience: str, *, result_type: str = "evaluation") -> tuple[str, str]:
    aud = validate_audience(audience)
    rt = validate_result_type(result_type)
    if (rt, aud) not in SYSTEM_PROMPTS:
        raise NotImplementedError(f"The {rt!r} result type is not built yet: it has no prompt for {aud!r}.")
    if facts.get("audience") != aud:
        raise ValueError(
            f"Facts were built for audience {facts.get('audience')!r}, not {aud!r}."
        )
    if facts.get("result_type") != rt:
        raise ValueError(f"Expected {rt} facts, got {facts.get('result_type')!r}.")
    all_caveat_codes(facts, rt)  # a bad code stops the run before the LLM call
    user_prompt = "Facts:\n" + json.dumps(facts_for_llm(facts), indent=2, ensure_ascii=False)
    return SYSTEM_PROMPTS[(rt, aud)], user_prompt
