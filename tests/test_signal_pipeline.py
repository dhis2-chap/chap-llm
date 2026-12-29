"""Signals from the real example files through the whole chain, without an LLM.

Code writes a plain correct reply from the facts. It must pass the check, and a reply damaged
in a way that would mislead the reader must not.
"""

import calendar
import json

import pytest
from chap_core.assessment.thresholds.params import CSumParams, PercentileParams, SeasonalParams
from chap_core.database.signal_tables import SignalLevel

from chap_llm.adapter.signal import load_signals
from chap_llm.check import check_reply
from chap_llm.contracts.audience import AUDIENCES, section_headings
from chap_llm.contracts.signal import LevelResult, SeasonalRule
from chap_llm.facts.signal import build_signal_facts
from chap_llm.prompt import build_prompt
from tests.factories_signal import make_level, make_signal


def _level(name, params, needed=0.5):
    return SignalLevel(name=name, output_code=name, threshold_params=params, alarm_threshold=needed)


POLICIES = {
    "default": None,
    "two levels": [
        _level("monitor", PercentileParams(type="percentile", quantile=0.75)),
        _level("action", PercentileParams(type="percentile", quantile=0.95)),
    ],
    "seasonal": [_level("signal", SeasonalParams(type="seasonal", std_multiplier=2.0), 0.4)],
    "c_sum": [_level("signal", CSumParams(type="c_sum", std_multiplier=1.96))],
}
METHOD = {
    "percentile": "the percentile method, from the cases reported at the same time of year",
    "seasonal": "the seasonal method, from the average number of cases at the same time of year",
    "c_sum": "the C-SUM method, from the average number of cases at the same time of year and just before and after it",
}
CLOSENESS = {
    "clearly_reached": "clearly above", "just_reached": "high enough but with an uncertain result against",
    "just_below": "not high enough but with an uncertain result against", "clearly_below": "clearly below",
}


def month(period: str) -> str:
    return f"{calendar.month_name[int(period[5:])]} {period[:4]}"


def correct_reply(facts, audience) -> str:
    """What a careful writer would say."""
    chance, rule = facts["chance"], facts["threshold_rule"]
    where = f"{facts['forecast']['location']} in {month(facts['forecast']['period'])}"
    if chance is None:
        if rule is None:  # several levels, each with its own method
            how = "An outbreak threshold could not be computed."
        else:
            years = rule["baseline_years_used"]
            enough = f"{years} year of past data is not enough to compute a threshold" if years else "There were no usable years of past data"
            how = f"The signal policy uses {METHOD[rule['strategy']].split(',')[0]}. {enough}."
        return as_json(
            audience, f"It could not be judged whether there is a signal for {where}.",
            ["No outbreak threshold could be computed.", how],
            "This says nothing about the risk of an outbreak.")
    if facts["signal"]["raised"]:
        at = f' at the level "{chance["level"]}"' if chance["level"] else ""
        outcome = f"A signal was raised{at} for {where}."
        meaning = "A signal is a warning, not a confirmed outbreak."
    else:
        outcome = f"No signal was raised for {where}."
        if chance["level"]:
            outcome += f' The level closest to being reached was "{chance["level"]}", but it was not reached.'
        meaning = "An outbreak can still happen."
    numbers = (f"The model gives a {chance['percent']}% chance that cases go above the outbreak threshold, "
               f"{CLOSENESS[chance['margin']]} the {chance['needed_percent']}% needed.")
    how = f"The outbreak threshold was set with {METHOD[rule['strategy']]}. It is based on {rule['baseline_years_used']} years of past data."
    return as_json(audience, outcome, [numbers, how], meaning)


def as_json(audience, outcome, details, meaning) -> str:
    """The same sentences, placed as each audience's reply has them."""
    numbers, how = details
    bodies = {"epidemiologist": [numbers, how, meaning], "district_health_officer": [f"{numbers} {meaning}", how]}
    sections = [{"heading": heading, "body": body} for heading, body
                in zip(section_headings(audience, "signal"), bodies.get(audience, []))]
    summary = outcome if sections else f"{outcome} {numbers} {meaning}"
    return json.dumps({"summary": summary, "sections": sections}, ensure_ascii=False)


def damaged_replies(facts, audience):
    """Name -> the correct reply with one misleading change."""
    reply, chance = correct_reply(facts, audience), facts["chance"]
    percent, needed = f"{chance['percent']}%", f"{chance['needed_percent']}%"
    yield "other outcome", (reply.replace("A signal was raised", "No signal was raised") if facts["signal"]["raised"]
                            else reply.replace("No signal was raised", "A signal was raised"))
    if percent != needed:
        yield "chances swapped", reply.replace(percent, "@").replace(needed, percent).replace("@", needed)
    yield "stated as a fact", reply.replace("A signal is a warning, not a confirmed outbreak.", "An outbreak is happening.").replace(
        "An outbreak can still happen.", "There is no risk of an outbreak.")
    yield "other place", reply.replace(facts["forecast"]["location"], "Vientiane Capital" if "Vientiane" not in facts["forecast"]["location"] else "Bokeo")
    yield "other year", reply.replace(facts["forecast"]["period"][:4], "2019")
    if audience != "decision_maker":
        used = facts["threshold_rule"]["baseline_years_used"]
        yield "other years of past data", reply.replace(f"based on {used} years", f"based on {used + 7} years")


def judged(path, policy, step=1):
    results = load_signals(path, levels=POLICIES[policy])[::step]
    return [(result, build_signal_facts(result, audience), audience)
            for result in results if result.raised is not None for audience in AUDIENCES]


@pytest.mark.parametrize("path, policy, step", [
    ("tests/data/eval.nc", "default", 1),
    ("tests/data/lao_naive_eval.nc", "seasonal", 97),
    ("tests/data/lao_simple_multistep_eval.nc", "two levels", 97),
    ("tests/data/lao_simple_multistep_eval.nc", "c_sum", 97),
])
def test_a_correct_reply_passes_and_a_damaged_one_does_not(path, policy, step):
    for result, facts, audience in judged(path, policy, step):
        cell = (result.location, result.period, result.horizon, audience)
        checked = check_reply(correct_reply(facts, audience), audience, facts, result_type="signal")
        assert checked.status == "ok", (cell, checked.problems)
        assert checked.caveats
        for damage, reply in damaged_replies(facts, audience):
            assert check_reply(reply, audience, facts, result_type="signal").status == "failed", (cell, damage)


# The example files have a threshold for every place, so these are made.
ONE_YEAR = LevelResult(name="signal", rule=SeasonalRule(std_multiplier=2), baseline_years_used=1, chance_needed=0.5)
NOT_JUDGED = {
    "no years": make_signal(make_level(chance=None)),
    "one year": make_signal(ONE_YEAR),
    "two levels": make_signal(make_level("monitor", None), make_level("action", None, rule=SeasonalRule(std_multiplier=2))),
}


@pytest.mark.parametrize("audience", AUDIENCES)
@pytest.mark.parametrize("case", NOT_JUDGED)
def test_a_forecast_that_could_not_be_judged(case, audience):
    facts = build_signal_facts(NOT_JUDGED[case], audience)
    system, _ = build_prompt(facts, audience, result_type="signal")
    assert "Give no chance" in system and "Go through every level" not in system
    reply = correct_reply(facts, audience)
    checked = check_reply(reply, audience, facts, result_type="signal")
    assert (checked.status, checked.problems) == ("ok", [])
    assert "not_judged" in [caveat.code for caveat in checked.caveats]
    wrong = {
        "no signal": reply.replace("It could not be judged whether there is a signal", "No signal was raised"),
        "a threshold": reply.replace("No outbreak threshold could be computed.", "The outbreak threshold was set from past data."),
        "no risk": reply.replace("This says nothing about the risk", "This means there is no risk"),
    }
    for damage, text in wrong.items():
        assert text != reply
        assert check_reply(text, audience, facts, result_type="signal").status == "failed", damage


def test_the_prompt_has_no_threshold_and_no_code_only_caveat():
    with_zero = 0
    for result, facts, audience in judged("tests/data/lao_simple_multistep_eval.nc", "default", 29):
        system, user = build_prompt(facts, audience, result_type="signal")
        with_zero += bool(facts["caveats_code_only"])
        assert "caveats_code_only" not in system + user and "zero_threshold" not in system + user
        sent = json.loads(user.removeprefix("Facts:\n"))
        assert set(sent["chance"]) == {"level", "percent", "needed_percent", "margin"}
        assert result.location not in system and result.period not in system
    assert with_zero  # else this test shows nothing
