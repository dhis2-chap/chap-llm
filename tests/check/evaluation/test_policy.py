"""Tests for output check step 5: the threshold strategy and baseline years are stated."""

import json
from pathlib import Path

import pytest

from chap_llm.check import check_reply
from tests.check.helpers import epidemiologist_sections
from chap_llm.facts import build_evaluation_facts

DATA = Path(__file__).parents[1] / "data"


def facts_with(policy):
    return {"outbreak_detection": {"alert_policy": policy}}


SHORT = facts_with({"strategy": "percentile", "baseline_years_requested": 5, "baseline_years_used": 2})
FULL = facts_with({"strategy": "percentile", "baseline_years_requested": 5, "baseline_years_used": 5})


def check(facts, body="Fine."):
    reply = json.dumps({
        "summary": "Fine.",
        "sections": epidemiologist_sections(body),
    })
    return check_reply(reply, "epidemiologist", facts)


def test_strategy_and_years_stated_pass():
    result = check(SHORT, body="Outbreaks use a percentile threshold. The baseline requested 5 years but only 2 were used.")
    assert result.status == "ok", result.problems


def test_years_can_be_stated_in_the_summary():
    reply = json.dumps({
        "summary": "The baseline was short (2 years used versus 5 requested).",
        "sections": epidemiologist_sections("A percentile threshold."),
    })
    assert check_reply(reply, "epidemiologist", SHORT).status == "ok"


def test_missing_strategy_is_reported():
    result = check(FULL, body="Outbreaks use a threshold.")
    assert result.problems == ["The text does not state the threshold strategy ('percentile') from the facts."]


@pytest.mark.parametrize("body", ["A moving average threshold.", "A moving_average threshold."])
def test_a_strategy_with_an_underscore_may_be_written_with_spaces(body):
    facts = facts_with({"strategy": "moving_average", "baseline_years_requested": 5, "baseline_years_used": 5})
    assert check(facts, body=body).status == "ok", check(facts, body=body).problems


def test_years_are_not_needed_when_all_requested_years_were_used():
    assert check(FULL, body="A percentile threshold.").status == "ok"


def test_missing_years_are_reported():
    result = check(SHORT, body="A percentile threshold on a short baseline.")
    assert len(result.problems) == 1
    assert "only 2 baseline years were used of the 5 requested" in result.problems[0]


def test_both_numbers_must_be_in_one_sentence_about_the_baseline():
    result = check(SHORT, body="A percentile threshold. The baseline is short, 2 years. There were 5 alerts.")
    assert len(result.problems) == 1


def test_no_alert_policy_means_nothing_is_checked():
    assert check({"outbreak_detection": {}}, body="Nothing here.").status == "ok"
    assert check({}, body="Nothing here.").status == "ok"


# ── real replies against the real Laos facts (needs chap-core installed) ──────

@pytest.fixture(scope="module")
def laos_facts(laos_evaluation):
    return build_evaluation_facts(laos_evaluation, "epidemiologist")


def test_real_claude_reply_states_strategy_and_years(laos_facts):
    reply = (DATA / "claude_epidemiologist.json").read_text()
    assert check_reply(reply, "epidemiologist", laos_facts).status == "ok"


def test_real_3b_reply_names_the_strategy_but_not_the_years(laos_facts):
    reply = (DATA / "qwen_epidemiologist.json").read_text()
    problems = check_reply(reply, "epidemiologist", laos_facts).problems
    policy_problems = [p for p in problems if "baseline years" in p or "threshold strategy" in p]
    assert len(policy_problems) == 1
    assert "baseline years were used" in policy_problems[0]


@pytest.mark.parametrize("outbreak_detection", [[], {"alert_policy": "percentile"}])
def test_facts_of_an_unexpected_shape_do_not_crash_the_check(outbreak_detection):
    assert check({"outbreak_detection": outbreak_detection}, body="Fine.").status == "ok"
