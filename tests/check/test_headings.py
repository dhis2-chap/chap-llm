"""Tests for the section headings per audience (part of output check step 1)."""

import json

import pytest

from chap_llm.check.parse import parse_reply
from chap_llm.contracts.audience import SECTION_HEADINGS


def reply_with_headings(headings):
    return json.dumps({
        "summary": "Fine.",
        "sections": [{"heading": h, "body": "Fine."} for h in headings],
    })


@pytest.mark.parametrize("audience,headings", SECTION_HEADINGS["evaluation"].items())
def test_the_right_headings_pass_for_every_audience(audience, headings):
    assert parse_reply(reply_with_headings(headings), audience).status == "ok"


def test_a_wrong_heading_is_reported_with_the_expected_ones():
    headings = ["Accuracy", "Bias", "Band coverage", "Outbreak detection"]
    result = parse_reply(reply_with_headings(headings), "epidemiologist")
    assert result.problems == [
        "sections: the epidemiologist reply must have exactly these headings, in this order: "
        "Accuracy, Calibration, Band coverage, Outbreak detection."
    ]


def test_a_missing_section_is_reported():
    result = parse_reply(reply_with_headings(["Signal reliability"]), "district_health_officer")
    assert result.status == "failed"
    assert "Signal reliability, Limitations" in result.problems[0]


def test_headings_in_the_wrong_order_are_reported():
    result = parse_reply(reply_with_headings(["Limitations", "Signal reliability"]), "district_health_officer")
    assert result.status == "failed"


def test_an_extra_section_is_reported():
    result = parse_reply(reply_with_headings(["Signal reliability", "Limitations", "Extra"]), "district_health_officer")
    assert result.status == "failed"


def test_decision_maker_sections_must_be_empty():
    result = parse_reply(reply_with_headings(["Accuracy"]), "decision_maker")
    assert result.problems == ["sections: the decision_maker reply must have an empty sections list"]


def test_the_problem_never_quotes_the_headings_the_model_wrote():
    result = parse_reply(reply_with_headings(["Vientiane"]), "district_health_officer")
    assert "Vientiane" not in result.problems[0]
