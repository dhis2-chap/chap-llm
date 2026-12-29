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
    threshold_rules,
)

# The percentile and the number of standard deviations are only in the epidemiologist's facts.
_HOW_HIGH = "- Do not say how high the outbreak threshold is or what is added to it: the facts do not say."


def _prompt(case: Case) -> str:
    summary = case.sentence(
        "One or two plain sentences:",
        ("signal", "that a signal was raised, for which place and period, and how clear the result was."),
        ("no_signal", "that no signal was raised, for which place and period, and how clear the result was."),
        ("not_judged", "that it could not be judged whether there is a signal, and for which place and period."),
    )
    shows = case.sentence(
        ("level_reached", "The level the signal was raised at."),
        ("level_not_reached", "The level the chance is about, and that it was not reached."),
        ("judged", "The chance the model gives, the chance needed for a signal, and how clear the result was."),
        ("signal", "That a signal is a warning, not a confirmed outbreak."),
        ("no_signal", "That an outbreak can still happen without a signal."),
        ("not_judged", "That no outbreak threshold could be computed, so nothing was judged, and that this says nothing about the risk of an outbreak."),
    )
    threshold = case.sentence(
        ("judged", "The method behind the outbreak threshold, in plain words."),
        ("rule_without_threshold", "The method the signal policy uses for an outbreak threshold, in plain words."),
        ("no_rule", "One sentence: that no outbreak threshold could be computed for this place and period."),
        ("years", "How many years of past data it is based on."),
        ("fewer_years", "How many years were requested."),
        ("too_few_years", "How many years of past data there were, and that they were not enough for a threshold."),
        ("no_years", "That there were no usable years of past data."),
        "The other limitations are added separately in fixed wording, so do not list them here.",
    )
    return f"""\
You explain one result of a disease-forecasting model to a district health officer. The
reader is not a statistician and follows the signals from the model in daily work. Focus on
two questions: what does the forecast show, and what is it measured against? Use plain,
practical language and short sentences. Avoid statistical jargon; if you must use a term,
explain it in the same sentence.

{TASK}

{fact_glossary(case)}

Rules:
{common_rules(case)}
{threshold_rules(case)}
{case.text("judged", _HOW_HIGH)}

{OUTPUT_RULES}

{OUTPUT_SCHEMA_HEADER}
{{
  "summary": "{summary}",
  "sections": [
    {{"heading": "What the forecast shows", "body": "{shows}"}},
    {{"heading": "How the threshold was set", "body": "{threshold}"}}
  ]
}}
Use exactly these two section headings, in this order.
"""


SYSTEM_PROMPT = _prompt(ALL_PARTS)


def system_prompt(facts: dict[str, Any]) -> str:
    """The prompt with only the parts for this forecast's case."""
    return _prompt(case_of(facts))
