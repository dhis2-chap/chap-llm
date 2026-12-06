"""Tests for output check steps 3 and 4: outbreak counts and status words."""

import json
from pathlib import Path

import pytest

from chap_llm.check import check_reply
from tests.check.helpers import epidemiologist_sections
from chap_llm.facts import build_evaluation_facts

DATA = Path(__file__).parent / "data"

FACTS = {
    "audience": "epidemiologist",
    "accuracy": {"crps_status": "low_error", "crps_norm": 0.123},
    "interval_coverage": {"status_10_90": "well_calibrated"},
    "outbreak_detection": {"counts": {"tp": 5, "fp": 0, "fn": 1, "tn": 0}},
    "caveats": ["short_baseline"],
}


def check(body="Fine.", summary="Fine.", caveats="The baseline is short."):
    reply = json.dumps({
        "summary": summary,
        "sections": epidemiologist_sections(body),
        "caveats": caveats,
    })
    return check_reply(reply, "epidemiologist", FACTS)


# ── counts ────────────────────────────────────────────────────────────────────

def test_counts_with_the_right_labels_pass():
    result = check(body="5 true positives, 0 false alarms and 1 missed outbreak. tp 5, fp 0, fn 1, tn: 0.")
    assert result.status == "ok", result.problems


def test_a_false_alarm_count_that_is_really_a_miss_is_caught():
    result = check(body="It caught 5 outbreaks, with 1 false alarm.")
    assert result.problems == ["sections.0.body: 'false alarm' is given as 1, but the facts say fp = 0."]


def test_wrong_code_count_is_caught():
    result = check(body="Counts: tp 1, fn 1.")
    assert result.problems == ["sections.0.body: 'tp' is given as 1, but the facts say tp = 5."]


def test_a_count_in_the_summary_is_checked_too():
    result = check(summary="There were 5 missed outbreaks.")
    assert result.problems == ["summary: 'missed' is given as 5, but the facts say fn = 1."]


def test_the_code_list_is_not_misread_as_number_before_label():
    # "tp 5, fp 0": the 5 sits before ", fp", which is not a label right after a number.
    assert check(body="tp 5, fp 0, fn 1, tn 0").status == "ok"


def test_counts_are_not_checked_when_the_facts_have_none():
    reply = json.dumps({"summary": "3 false alarms.", "sections": [], "caveats": "x"})
    assert check_reply(reply, "decision_maker", {"n": 3, "outbreak_detection": {"counts": None}}).status == "ok"


# ── statuses ──────────────────────────────────────────────────────────────────

def test_status_codes_and_field_names_from_the_facts_pass():
    result = check(body="The error is low_error (crps_norm 0.123), coverage well_calibrated, see short_baseline.")
    assert result.status == "ok", result.problems


def test_an_invented_status_is_caught():
    result = check(body="The error level is high_error.")
    assert result.problems == ["sections.0.body: a snake_case word is not a status, code or field in the facts."]


def test_each_invented_status_is_reported_once_per_field():
    result = check(body="high_error, high_error and bad_coverage.")
    assert len(result.problems) == 2


def test_ordinary_words_are_not_statuses():
    assert check(body="The model has low error and is well calibrated.").status == "ok"


# ── real replies against the real Laos facts (needs chap-core installed) ──────

@pytest.fixture(scope="module")
def laos_facts(laos_evaluation):
    return build_evaluation_facts(laos_evaluation, "epidemiologist")


def test_real_claude_reply_has_no_false_alarms_from_counts_or_statuses(laos_facts):
    reply = (DATA / "claude_epidemiologist.json").read_text()
    assert check_reply(reply, "epidemiologist", laos_facts).status == "ok"


def test_a_wrong_count_before_a_full_stop_is_caught():
    result = check(body="Counts: tp 5, fn 3.")
    assert result.status == "failed"
    assert any("fn" in p and "= 1" in p for p in result.problems)


def test_a_count_before_a_decimal_is_not_read_as_a_count():
    assert check(body="The fn 0.123 value is the crps_norm.").status == "ok"


def test_a_count_with_a_thousands_separator_is_read_whole():
    facts = {**FACTS, "outbreak_detection": {"counts": {"tp": 5, "fp": 0, "fn": 1, "tn": 1234}}}
    reply = json.dumps({
        "summary": "Fine.",
        "sections": epidemiologist_sections("There were 1,234 true negatives. tn 1,234."),
        "caveats": "The baseline is short.",
    })
    assert check_reply(reply, "epidemiologist", facts).status == "ok"
    wrong = reply.replace("1,234 true", "1,235 true")
    problems = check_reply(wrong, "epidemiologist", facts).problems
    assert any("1,235" in p and "tn = 1234" in p for p in problems)
