"""The caveat sentences of a signal: written by code, not by the LLM.

The facts layer lists the caveat codes that apply (``facts["caveats"]``, and
``facts["caveats_code_only"]`` for what the LLM must not know).
``chap_llm.facts.caveats.build_caveats`` turns each code into one fixed sentence for the
audience, from the table here.

Tone per audience:
- epidemiologist: technical words are fine (samples, backtest).
- district_health_officer: plain words about what the result means in practice.
- decision_maker: short, no method names.

A sentence in CAVEAT_TEXTS has no digits and no code words, and every code the facts layer
can emit has a sentence for every audience (the tests enforce both).

One exception: the decision maker first gets a sentence about how an outbreak was defined,
with code ``threshold_rule`` (``THRESHOLD_RULE_CODE``), because its short reply does not state
it. It is built from the facts, so it has digits (the years of past data) and no entry in
CAVEAT_TEXTS. It replaces ``short_baseline`` and carries that warning.
"""

from __future__ import annotations

from typing import Any

CAVEAT_TEXTS: dict[str, dict[str, str]] = {
    "signal_not_outbreak": {
        "epidemiologist": "A signal is a warning based on a forecast, not a confirmed outbreak.",
        "district_health_officer": "A signal warns of a possible outbreak; it does not confirm one.",
        "decision_maker": "A signal is a warning, not a confirmed outbreak.",
    },
    "no_signal_not_safe": {
        "epidemiologist": "No signal means the chance was below the one the signal policy asks for, not that an outbreak is ruled out.",
        "district_health_officer": "No signal does not mean there is no risk; an outbreak is still possible.",
        "decision_maker": "An outbreak is still possible without a signal.",
    },
    "not_judged": {
        "epidemiologist": "No outbreak threshold could be computed for this place and period, so the forecast could not be judged; this is not the same as no signal.",
        "district_health_officer": "The forecast could not be checked for a signal, because there is no outbreak threshold for this place and period; this does not mean the risk is low.",
        "decision_maker": "The forecast could not be checked for a signal, which does not mean the risk is low.",
    },
    # Also with few forecast samples, when the two percentages can be far apart (80% with 50%
    # needed and 10 samples). So only the epidemiologist, who is told about the samples, reads "close".
    "near_limit": {
        "epidemiologist": "The chance is close to the chance needed, given the number of forecast samples, so a somewhat different forecast could have given another result.",
        "district_health_officer": "The result is uncertain: a somewhat different forecast could have given another result.",
        "decision_maker": "This result is uncertain, and a somewhat different forecast could have changed it.",
    },
    "short_baseline": {
        "epidemiologist": "The outbreak threshold rests on fewer years of past data than requested, or than a stable threshold needs, so it is less reliable.",
        "district_health_officer": "The outbreak threshold was set from fewer years of past data than it should be, so it may be less reliable.",
        "decision_maker": "The outbreak threshold rests on less past data than it should.",
    },
    "zero_threshold": {
        "epidemiologist": "The outbreak threshold is below one case, so a single reported case counts as an outbreak here.",
        "district_health_officer": "The outbreak threshold is so low here that a single reported case counts as an outbreak.",
        "decision_maker": "Here, a single reported case is enough to count as an outbreak.",
    },
    "level_not_judged": {
        "epidemiologist": "At least one other level of the signal policy has no outbreak threshold, so it is not known whether the forecast would have reached it.",
        "district_health_officer": "At least one other level of the signal policy could not be checked, so it is not known whether the forecast would have reached it.",
        "decision_maker": "The forecast could not be checked against every level of the signal policy.",
    },
    "backtest_signal": {
        "epidemiologist": "This result comes from a backtest, not from a live forecast.",
        "district_health_officer": "This result comes from a test on past data, so it says nothing about the situation now.",
        "decision_maker": "This result comes from a test on past data, not from a live forecast.",
    },
    "default_policy": {
        "epidemiologist": "The signal policy is a built-in default, not one set by the country, so its rules may not fit local practice.",
        "district_health_officer": "The rules for raising a signal are a built-in default, not ones set by the country.",
        "decision_maker": "The signal policy used is a built-in default, not one set by the country.",
    },
    "thresholds_unvalidated": {
        "epidemiologist": "The limits that decide whether a chance is described as close to the chance needed are provisional and not yet validated by experts.",
        "district_health_officer": "The rules for calling a result clear or uncertain are provisional and have not been checked by experts yet.",
        "decision_maker": "The rules for calling a result clear or uncertain have not been validated by experts yet.",
    },
}

# Audiences whose reply does not state the threshold rule: code writes it as the first
# caveat instead. The decision maker reply is a two-sentence summary with no sections.
THRESHOLD_RULE_STATED_BY_CODE = frozenset({"decision_maker"})

# The code of the computed sentence. It is not in CAVEAT_TEXTS.
THRESHOLD_RULE_CODE = "threshold_rule"

# What each strategy sets the threshold from, in plain words. "Time of year" is the calendar
# month or week; C-SUM also uses the one before and the one after it.
_SET_FROM = {
    "percentile": "the cases reported at the same time of year",
    "seasonal": "the average number of cases at the same time of year",
    "c_sum": "the average number of cases around the same time of year",
}

# When nothing could be judged. With several levels, each with its own rule, the facts give no
# rule at all. So this names no level and no strategy: it is true for one level and for several.
# It gives no years either: there is no threshold they could make less reliable.
_RULE_NOT_JUDGED = (
    "Under the signal policy, an outbreak means more cases than a threshold set from past cases,"
    " but no threshold could be worked out for this place and period."
)


def caveat_sentences(codes: list[str], audience: str, facts: dict[str, Any]) -> list[tuple[str, str]]:
    """``(code, sentence)`` pairs for these known codes, in the same order, for this audience.

    For an audience in ``THRESHOLD_RULE_STATED_BY_CODE``, a sentence about how an outbreak was
    defined (code ``threshold_rule``) comes first, built from the facts. It carries the
    warning of ``short_baseline``, which is then left out. The codes and the audience are
    already validated by ``build_caveats``.
    """
    sentences = []
    if audience in THRESHOLD_RULE_STATED_BY_CODE and "threshold_rule" in facts:
        if facts.get("chance") is None:
            sentence = _RULE_NOT_JUDGED
        else:
            # the facts layer decided whether the past data is too short; not decided again here
            sentence = _rule_sentence(facts, short="short_baseline" in codes)
            codes = [code for code in codes if code != "short_baseline"]
        sentences.append((THRESHOLD_RULE_CODE, sentence))
    return sentences + [(code, CAVEAT_TEXTS[code][audience]) for code in codes]


def _rule_sentence(facts: dict[str, Any], short: bool) -> str:
    """For example: "An outbreak was defined as more cases than a threshold set from the
    average number of cases at the same time of year, using only 3 years of past data, so the
    outbreak threshold may be less reliable." """
    rule = facts["threshold_rule"]
    used, requested = rule["baseline_years_used"], rule["baseline_years_requested"]
    # each level has its own threshold, so with several levels say which one this is. "For the
    # level", not "at the level": without a signal the level was not reached
    level = facts["chance"]["level"]
    start = f'For the level "{level}" of the signal policy, an outbreak' if level else "An outbreak"
    sentence = f"{start} was defined as more cases than a threshold set from {_SET_FROM[rule['strategy']]}"
    if not short:
        return f"{sentence}, using {_years(used)} of past data."
    years = f"only {_years(used)}" if requested is None else f"{used} of the {requested} requested years"
    return f"{sentence}, using {years} of past data, so the outbreak threshold may be less reliable."


def _years(n: int) -> str:
    return f"{n} year{'' if n == 1 else 's'}"
