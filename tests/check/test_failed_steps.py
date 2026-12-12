"""CheckResult.failed_steps names the check steps that found a problem, so the eval harness
can count them without reading the problem messages."""

import json

import pytest

from chap_llm.check import check_reply
from tests.check.helpers import epidemiologist_sections

FACTS = {
    "audience": "epidemiologist",
    "locations": [{"location": "Bokeo"}],
    "accuracy": {"crps": 4.211, "error_level": "low_error"},
    "outbreak_detection": {
        "counts": {"tp": 5, "fp": 0, "fn": 1, "tn": 0},
        "alert_policy": {"strategy": "percentile", "baseline_years_requested": 5, "baseline_years_used": 5},
    },
    "caveats": [],
}


def check(body, audience="epidemiologist"):
    sections = epidemiologist_sections(body) if audience == "epidemiologist" else []
    return check_reply(json.dumps({"summary": "Fine.", "sections": sections}), audience, FACTS)


def test_a_reply_that_passes_has_no_failed_steps():
    result = check("Bokeo has CRPS 4.211 with a percentile threshold.")
    assert result.status == "ok", result.problems
    assert result.failed_steps == []


@pytest.mark.parametrize("body, step", [
    ("Bokeo has CRPS 9.9 with a percentile threshold.", "numbers"),
    ("It caught 5 outbreaks, with 1 false alarm. A percentile threshold.", "counts"),
    ("The error is high_error. A percentile threshold.", "statuses"),
    ("Phongsaly has CRPS 4.211. A percentile threshold.", "names"),
    ("Bokeo has CRPS 4.211.", "policy"),
])
def test_each_step_is_named_when_it_finds_a_problem(body, step):
    assert check(body).failed_steps == [step]


def test_several_steps_are_named_once_each_in_check_order():
    result = check("Phongsaly has CRPS 9.9. Phongsaly has CRPS 9.8.")
    assert result.failed_steps == ["numbers", "names", "policy"]


@pytest.mark.parametrize("reply", [
    "not json",
    json.dumps({"summary": "Fine.", "sections": [{"heading": "Wrong", "body": "Fine."}]}),
])
def test_a_reply_that_fails_to_parse_or_has_wrong_headings_fails_the_parse_step(reply):
    assert check_reply(reply, "epidemiologist", FACTS).failed_steps == ["parse"]


def test_the_policy_step_is_not_run_for_the_decision_maker():
    result = check("unused", audience="decision_maker")
    assert result.status == "ok", result.problems
    assert result.failed_steps == []
