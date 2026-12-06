"""Tests for output check step 5: every caveat code in the facts is mentioned in the caveats text."""

import json
from pathlib import Path

import pytest

from chap_llm.check import check_reply
from chap_llm.facts import build_evaluation_facts

DATA = Path(__file__).parent / "data"

FACTS = {"caveats": ["backtest_only", "short_baseline", "few_splits"]}


def check(caveats):
    reply = json.dumps({"summary": "Fine.", "sections": [], "caveats": caveats})
    return check_reply(reply, "decision_maker", FACTS)


def test_codes_written_in_the_models_own_words_pass():
    result = check("This is a backtest. The baseline is short. There were only two splits.")
    assert result.status == "ok", result.problems


def test_the_code_itself_counts_as_a_mention():
    assert check("backtest_only, short_baseline, few_splits").status == "ok"


def test_the_code_with_spaces_counts_as_a_mention():
    assert check("Backtest only. Short baseline. Few splits.").status == "ok"


def test_a_missing_caveat_is_reported_with_its_code():
    result = check("This is a backtest. There were few cases and two splits.")
    assert result.problems == ["caveats: the facts list the caveat 'short_baseline', but the text does not mention it."]


def test_every_missing_caveat_is_reported():
    result = check("Nothing to add.")
    assert len(result.problems) == 3


def test_facts_without_caveats_need_none():
    reply = json.dumps({"summary": "Fine.", "sections": [], "caveats": "Nothing."})
    assert check_reply(reply, "decision_maker", {"audience": "decision_maker"}).status == "ok"


# ── real replies against the real Laos facts (needs chap-core installed) ──────

@pytest.fixture(scope="module")
def laos_facts(laos_evaluation):
    return build_evaluation_facts(laos_evaluation, "epidemiologist")


def test_real_claude_reply_covers_every_caveat(laos_facts):
    reply = (DATA / "claude_epidemiologist.json").read_text()
    assert check_reply(reply, "epidemiologist", laos_facts).status == "ok"


def test_real_claude_decision_maker_reply_covers_caveats_in_plain_words(laos_evaluation):
    """It says '2 years of past data instead of the 5 requested' and 'avoid false alarms'
    without the words 'baseline' or 'non-outbreak'. That still covers both codes."""
    dm_facts = build_evaluation_facts(laos_evaluation, "decision_maker")
    reply = (DATA / "claude_decision_maker.json").read_text()
    assert check_reply(reply, "decision_maker", dm_facts).status == "ok"


def test_real_3b_reply_misses_the_baseline_and_model_version_caveats(laos_facts):
    reply = (DATA / "qwen_epidemiologist.json").read_text()
    problems = check_reply(reply, "epidemiologist", laos_facts).problems
    missed = [p.split("'")[1] for p in problems if p.startswith("caveats:") and "mention" in p]
    assert missed == ["short_baseline", "model_version_unknown"]


@pytest.mark.parametrize("text", [
    "These labels have not been validated by experts.",
    "The bands are unverified.",
    "The bands are preliminary.",
])
def test_other_ways_of_saying_unvalidated_pass(text):
    reply = json.dumps({"summary": "Fine.", "sections": [], "caveats": text})
    assert check_reply(reply, "decision_maker", {"caveats": ["thresholds_unvalidated"]}).status == "ok"


def test_a_caveat_that_is_not_a_plain_code_is_reported():
    reply = json.dumps({"summary": "Fine.", "sections": [], "caveats": "Fine."})
    result = check_reply(reply, "decision_maker", {"caveats": [{"code": "short_baseline"}]})
    assert result.status == "failed"
    assert "cannot be checked" in result.problems[0]


def test_caveats_given_as_one_string_are_checked_as_one_code():
    reply = json.dumps({"summary": "Fine.", "sections": [], "caveats": "Fine."})
    result = check_reply(reply, "decision_maker", {"caveats": "backtest_only"})
    assert len(result.problems) == 1 and "backtest_only" in result.problems[0]


def test_a_code_with_a_regex_character_does_not_crash():
    reply = json.dumps({"summary": "Fine.", "sections": [], "caveats": "Fine."})
    result = check_reply(reply, "decision_maker", {"caveats": ["x(y"]})
    assert result.status == "failed"
