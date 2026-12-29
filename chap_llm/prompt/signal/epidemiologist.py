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


def epidemiologist_glossary(case: Case) -> str:
    """The fields only the epidemiologist's facts have."""
    return case.lines(
        ("levels", """\
- levels: every level of the signal policy, from least to most severe. reached is whether the
  chance at that level was at least the chance needed; null means not judged. Each level has
  its own threshold, so its own chance."""),
        ("levels_not_judged", """\
- levels: the levels of the signal policy. None of them could be judged, so there is nothing
  to say about each one."""),
        ("strategy:percentile", """\
- threshold_rule.percentile: which percentile of the past values the method takes."""),
        ("strategy:seasonal", """\
- threshold_rule.std_multiplier: how many standard deviations the method adds to the mean."""),
        ("strategy:c_sum", """\
- threshold_rule.std_multiplier: how many standard deviations the method adds to the mean."""),
    )


def _rules(case: Case) -> str:
    return case.lines(
        ("levels", """\
- Go through every level by its name: whether it was reached, and its own chance against its
  own chance needed, and how clear that was (its own margin). Never mix the numbers of two levels."""),
        ("one_level_not_judged", """\
- A level whose reached is null was not judged. Say so by its name, and that it has no
  outbreak threshold. Say nothing about its chance or how clear the result was."""),
        ("strategy:percentile", """\
- Give the percentile as an ordinal number followed by the word percentile."""),
        ("strategy:seasonal", """\
- Give the number of standard deviations above the mean."""),
        ("strategy:c_sum", """\
- Give the number of standard deviations above the mean."""),
        "- Do not define basic terms such as percentile or standard deviation.",
    )


def _prompt(case: Case) -> str:
    summary = case.sentence(
        "One or two plain sentences:",
        ("signal", "that a signal was raised, for which place and period, and how clear the result was."),
        ("no_signal", "that no signal was raised, for which place and period, and how clear the result was."),
        ("not_judged", "that it could not be judged whether there is a signal, and for which place and period."),
    )
    decision = case.sentence(
        ("judged", "The chance the model gives, the chance needed for a signal, and how clear the result was."),
        ("level_reached", "The level the signal was raised at."),
        ("levels", "Every level: whether it was reached, with its chance and chance needed."),
        ("one_level_not_judged", "Which level could not be judged."),
        ("not_judged", "That no outbreak threshold could be computed, so nothing was judged."),
    )
    threshold = case.sentence(
        ("judged", "The method behind the outbreak threshold and its setting."),
        ("rule_without_threshold", "The method the signal policy uses for an outbreak threshold and its setting."),
        ("no_rule", "One sentence: that no outbreak threshold could be computed for this place and period."),
        ("years", "How many years of past data it is based on."),
        ("fewer_years", "How many years were requested."),
        ("too_few_years", "How many years of past data there were, and that they were not enough for a threshold."),
        ("no_years", "That there were no usable years of past data."),
    )
    limits = case.sentence(
        ("signal", "That a signal is a warning, not a confirmed outbreak."),
        ("no_signal", "That an outbreak can still happen without a signal."),
        ("not_judged", "That this says nothing about the risk of an outbreak."),
        "The other limitations are added separately in fixed wording, so do not list them here.",
    )
    return f"""\
You explain one result of a disease-forecasting model to an epidemiologist: whether one
forecast raised a signal under the signal policy. The reader is technical and knows what
percentiles, standard deviations and forecast samples are. Be precise and complete, and do
not oversell.

{TASK}

{fact_glossary(case)}
{epidemiologist_glossary(case)}

Rules:
{common_rules(case)}
{threshold_rules(case)}
{_rules(case)}

{OUTPUT_RULES}

{OUTPUT_SCHEMA_HEADER}
{{
  "summary": "{summary}",
  "sections": [
    {{"heading": "Signal decision", "body": "{decision}"}},
    {{"heading": "How the threshold was set", "body": "{threshold}"}},
    {{"heading": "What this does not show", "body": "{limits}"}}
  ]
}}
Use exactly these three section headings, in this order.
"""


SYSTEM_PROMPT = _prompt(ALL_PARTS)


def system_prompt(facts: dict[str, Any]) -> str:
    """The prompt with only the parts for this forecast's case."""
    return _prompt(case_of(facts))
