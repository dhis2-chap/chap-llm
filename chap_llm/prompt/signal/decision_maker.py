from __future__ import annotations

from typing import Any

from chap_llm.prompt.signal.shared import (
    ALL_PARTS,
    OUTPUT_RULES,
    OUTPUT_SCHEMA_HEADER,
    TASK,
    Case,
    case_of,
    common_rules,
    fact_glossary,
)


def _prompt(case: Case) -> str:
    summary = case.sentence(
        "Two plain sentences.",
        ("signal", "First: that a signal was raised, for which place and period."),
        ("level_reached", "Name the level of the signal too."),
        ("signal", "Second: the chance the model gives against the chance needed, how clear the result was, and that a signal is a warning, not a confirmed outbreak."),
        ("no_signal", "First: that no signal was raised, for which place and period. Second: the chance the model gives against the chance needed, how clear the result was, and that an outbreak can still happen."),
        ("level_not_reached", "Name the level the chance is about, as a level that was not reached."),
        ("not_judged", "First: that it could not be judged whether there is a signal, for which place and period. Second: that this says nothing about the risk of an outbreak."),
    )
    return f"""\
You explain one result of a disease-forecasting model to a decision maker who allocates
resources at national level. The reader has little time and no technical background. Say
what the result is and how firm it is. Be honest and measured: do not alarm and do not
reassure.

{TASK}

{fact_glossary(case)}

Rules:
{common_rules(case)}
- Use everyday words. Name no technical methods.
- Keep it short: the summary is two sentences.
- Leave out how the outbreak threshold was set and the years of past data: code adds that
  sentence separately.

{OUTPUT_RULES}

{OUTPUT_SCHEMA_HEADER}
{{
  "summary": "{summary}",
  "sections": []
}}
"sections" must always be an empty list.
"""


SYSTEM_PROMPT = _prompt(ALL_PARTS)


def system_prompt(facts: dict[str, Any]) -> str:
    """The prompt with only the parts for this forecast's case."""
    return _prompt(case_of(facts))
