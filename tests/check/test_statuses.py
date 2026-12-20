"""Tests for the shared status check: every snake_case status or code word is in the facts."""

import json

from chap_llm.check import check_reply
from tests.check.helpers import epidemiologist_sections

FACTS = {
    "audience": "epidemiologist",
    "accuracy": {"crps_status": "low_error", "crps_norm": 0.123},
    "interval_coverage": {"status_10_90": "well_calibrated"},
    "outbreak_detection": {"counts": {"tp": 5, "fp": 0, "fn": 1, "tn": 0}},
    "caveats": ["short_baseline"],  # the codes the facts layer lists
}


def check(body="Fine.", summary="Fine."):
    reply = json.dumps({
        "summary": summary,
        "sections": epidemiologist_sections(body),
    })
    return check_reply(reply, "epidemiologist", FACTS)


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
