"""Tests for the output check, step 1: valid JSON in the agreed shape.

The broken replies in tests/check/data/ are real replies from claude-sonnet-5-5
(FINDINGS.md section 11).
"""

import json
from pathlib import Path

import pytest

from chap_llm.check.parse import parse_reply
from chap_llm.contracts.audience import SECTION_HEADINGS
from tests.check.helpers import epidemiologist_sections

DATA = Path(__file__).parent / "data"


def read(name: str) -> str:
    return (DATA / name).read_text()


def reply_with(**overrides) -> str:
    """A small valid reply, with fields replaced for the case under test."""
    data = {
        "summary": "A short summary.",
        "sections": epidemiologist_sections("Some text."),
    } | overrides
    return json.dumps(data)


# ── valid replies ─────────────────────────────────────────────────────────────

def test_real_valid_reply_passes():
    result = parse_reply(read("qwen_decision_maker_valid.json"), "decision_maker")
    assert result.status == "ok"
    assert result.problems == []
    assert result.explanation.sections == []
    assert result.explanation.summary.startswith("The system has low forecast error")


def test_reply_wrapped_in_a_code_fence_passes():
    fenced = "```json\n" + reply_with() + "\n```"
    result = parse_reply(fenced, "epidemiologist")
    assert result.status == "ok"
    assert result.explanation.sections[0].heading == "Accuracy"


# ── JSON syntax errors: the failure path ──────────────────────────────────────

def test_missing_closing_bracket_fails_and_says_where():
    reply = read("claude_district_health_officer_missing_bracket.txt")
    result = parse_reply(reply, "district_health_officer")
    assert result.status == "failed"
    assert result.explanation is None
    assert len(result.problems) == 1
    assert "not valid JSON" in result.problems[0] and "line 1, column" in result.problems[0]
    assert result.raw_reply == reply  # kept for debugging


def test_trailing_comma_fails():
    result = parse_reply(read("claude_decision_maker_trailing_comma.txt"), "decision_maker")
    assert result.status == "failed"
    assert "not valid JSON" in result.problems[0]


def test_prose_around_the_json_is_not_stripped():
    result = parse_reply("Here is the explanation:\n" + reply_with(), "epidemiologist")
    assert result.status == "failed"


# ── shape errors ──────────────────────────────────────────────────────────────

def test_reply_that_is_not_an_object_fails():
    result = parse_reply("[1, 2, 3]", "epidemiologist")
    assert result.status == "failed"
    assert "JSON object" in result.problems[0]


def test_missing_and_wrong_type_fields_are_named():
    result = parse_reply(json.dumps({"summary": "ok", "sections": "not a list"}), "epidemiologist")
    assert result.status == "failed"
    assert any(p.startswith("sections:") for p in result.problems)


def test_empty_text_fields_fail():
    result = parse_reply(reply_with(summary="   "), "epidemiologist")
    assert result.status == "failed"
    assert any(p.startswith("summary:") for p in result.problems)


# ── audience rule ─────────────────────────────────────────────────────────────

def test_decision_maker_with_sections_fails():
    result = parse_reply(reply_with(), "decision_maker")
    assert result.status == "failed"
    assert "empty sections" in result.problems[0]


def test_a_decision_maker_reply_without_sections_passes():
    """Its reply schema has only a summary (chap_llm/check/schema.py), so the key may be missing."""
    result = parse_reply(json.dumps({"summary": "Fine."}), "decision_maker")
    assert result.status == "ok", result.problems
    assert result.explanation.sections == []


def test_other_audiences_still_need_sections():
    assert parse_reply(json.dumps({"summary": "Fine."}), "epidemiologist").status == "failed"


def test_epidemiologist_with_sections_passes():
    assert parse_reply(reply_with(), "epidemiologist").status == "ok"


def test_unknown_audience_raises():
    with pytest.raises(ValueError):
        parse_reply(reply_with(), "journalist")


# ── privacy ───────────────────────────────────────────────────────────────────

def test_problem_messages_never_contain_the_reply_text():
    """A wrong type for a field must not echo the value (it can hold a location name)."""
    result = parse_reply(reply_with(summary=["Vientiane"]), "epidemiologist")
    assert result.status == "failed"
    assert "Vientiane" not in " ".join(result.problems)


def test_raw_reply_is_not_in_repr_or_model_dump():
    result = parse_reply("Vientiane, not json", "epidemiologist")
    assert "Vientiane" not in repr(result)
    assert "raw_reply" not in result.model_dump()


def test_a_deeply_nested_reply_fails_instead_of_crashing():
    result = parse_reply("[" * 100000, "epidemiologist")
    assert result.status == "failed"
    assert "nested too deeply" in result.problems[0]


def test_an_extra_key_in_the_reply_fails():
    reply = json.dumps({"summary": "ok", "sections": [], "note": "Sensitivity was 93.3 %"})
    result = parse_reply(reply, "decision_maker")
    assert result.status == "failed"
    assert result.problems == ["reply: unexpected key."]


def test_an_extra_key_in_a_section_fails():
    sections = [{"heading": h, "body": "ok", "extra": "x"} for h in SECTION_HEADINGS["evaluation"]["district_health_officer"]]
    reply = json.dumps({"summary": "ok", "sections": sections})
    result = parse_reply(reply, "district_health_officer")
    assert result.status == "failed"
    assert all(p.endswith("unexpected key.") and "extra" not in p for p in result.problems)


def test_a_very_long_number_fails_instead_of_crashing():
    result = parse_reply('{"summary": ' + "9" * 5000 + "}", "decision_maker")
    assert result.status == "failed"
    assert "number in it is too long" in result.problems[0]


def test_a_key_that_looks_like_data_is_not_repeated_in_the_problem():
    reply = json.dumps({"summary": "x", "sections": [], "Vientiane 99 alerts": "z"})
    result = parse_reply(reply, "decision_maker")
    assert "Vientiane" not in " ".join(result.problems)
