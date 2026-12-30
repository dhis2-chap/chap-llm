"""Tests for the three signal system prompts, and for the parts code leaves out."""

import json
import re

import pytest

from chap_llm.contracts.audience import AUDIENCES, section_headings
from chap_llm.prompt.signal import decision_maker, district_health_officer, epidemiologist
from tests.check.signal.sample_facts import EXAMPLES, signal_facts
from tests.facts.test_terms import REPLACED, TERMS

MODULES = {
    "epidemiologist": epidemiologist,
    "district_health_officer": district_health_officer,
    "decision_maker": decision_maker,
}
CASES = [(example, audience) for example in EXAMPLES for audience in AUDIENCES]
# The caveat codes in ARCHITECTURE.md ("Signals") that the LLM may see: all but zero_threshold.
CAVEAT_CODES = [
    "signal_not_outbreak", "no_signal_not_safe", "not_judged", "near_limit", "short_baseline", "level_not_judged",
    "backtest_signal", "default_policy", "thresholds_unvalidated",
]


def flat(text: str) -> str:
    """The rules wrap over several lines."""
    return " ".join(text.split())


def prompt(example: str, audience: str) -> str:
    return flat(MODULES[audience].system_prompt(signal_facts(example, audience)))


def everything(audience: str) -> str:
    return flat(MODULES[audience].SYSTEM_PROMPT)


@pytest.mark.parametrize("example,audience", CASES)
def test_the_json_structure_is_valid_and_has_the_headings(example, audience):
    structure = re.search(r"\{.*\}", prompt(example, audience).split("JSON structure:")[1]).group()
    headings = tuple(section["heading"] for section in json.loads(structure)["sections"])
    assert headings == section_headings(audience, "signal")


@pytest.mark.parametrize("example,audience", CASES)
def test_the_full_prompt_has_every_sentence_of_the_case_prompts(example, audience):
    """The prompt hash is taken from SYSTEM_PROMPT, so it must change whenever a case prompt does."""
    full = everything(audience)
    assert [s for s in re.split(r'[.:"] *', prompt(example, audience)) if s not in full] == []


# A text, and the examples whose prompt has it. In every other prompt it would be text that does
# not apply, which small models copy.
PARTS = {
    "Say in plain words that a signal was raised": lambda f: f["signal"]["raised"] is True,
    "Say in plain words that no signal was raised": lambda f: f["signal"]["raised"] is False,
    "Say in plain words that it could not be judged": lambda f: f["signal"]["raised"] is None,
    "A signal is a warning, not a confirmed outbreak": lambda f: f["signal"]["raised"] is True,
    "No signal does not mean that the place is safe": lambda f: f["signal"]["raised"] is False,
    "Give both percentages": lambda f: f["chance"] is not None,
    "Never call the chance needed a threshold": lambda f: f["chance"] is not None,
    "signal.level": lambda f: f["signal"]["level"] is not None,
    "Name it, and say that it was not reached": lambda f: f["signal"]["raised"] is False and f["chance"]["level"] is not None,
    "It does not make an outbreak certain": lambda f: _chances(f) & {100},
    "It does not make an outbreak impossible": lambda f: _chances(f) & {0},
    "just_reached": lambda f: "just_reached" in _margins(f),
    "clearly_reached": lambda f: "clearly_reached" in _margins(f),
    "just_below": lambda f: "just_below" in _margins(f),
    "clearly_below": lambda f: "clearly_below" in _margins(f),
    # two of them in one prompt would contradict each other
    "The chance was high enough, but the result is uncertain": lambda f: f["audience"] != "decision_maker" and _margin(f) == "just_reached",
    "The chance was not high enough, but the result is uncertain": lambda f: f["audience"] != "decision_maker" and _margin(f) == "just_below",
    "The chance was clearly above the chance needed": lambda f: f["audience"] != "decision_maker" and _margin(f) == "clearly_reached",
    "The chance was clearly below the chance needed": lambda f: f["audience"] != "decision_maker" and _margin(f) == "clearly_below",
    "that week number": lambda f: "W" in f["forecast"]["period"],
}
# The same, for the audiences that are told about the threshold rule or about every level.
SOME_AUDIENCES_PARTS = {
    "percentile method": (("epidemiologist", "district_health_officer"), lambda f: _rule(f, "strategy") == "percentile"),
    "seasonal method": (("epidemiologist", "district_health_officer"), lambda f: _rule(f, "strategy") == "seasonal"),
    "C-SUM method": (("epidemiologist", "district_health_officer"), lambda f: _rule(f, "strategy") == "c_sum"),
    "Fewer years were used than requested": (("epidemiologist", "district_health_officer"), lambda f: "short_baseline" in f["caveats"] and f["threshold_rule"]["baseline_years_requested"]),
    "Do not write how many years were requested": (("epidemiologist", "district_health_officer"), lambda f: (
        f["chance"] and "short_baseline" not in f["caveats"]
        and f["threshold_rule"]["baseline_years_used"] < (f["threshold_rule"]["baseline_years_requested"] or 0))),
    "there were no usable years": (("epidemiologist", "district_health_officer"), lambda f: _rule(f, "baseline_years_used") == 0),
    # with no threshold, the reply must not say that one was set or what it is based on
    "Say that the outbreak threshold was set with": (("epidemiologist", "district_health_officer"), lambda f: f["chance"]),
    "Say how many years of past data the threshold is based on": (("epidemiologist", "district_health_officer"), lambda f: f["chance"]),
    "There is no outbreak threshold here": (("epidemiologist", "district_health_officer"), lambda f: not f["chance"]),
    "that this was not enough to compute": (
        ("epidemiologist", "district_health_officer"), lambda f: not f["chance"] and (_rule(f, "baseline_years_used") or 0) > 0),
    # several levels and none judged: each has its own rule, so the facts give none
    "Name no method, and say nothing about how many years": (("epidemiologist", "district_health_officer"), lambda f: f["threshold_rule"] is None),
    "The method the signal policy uses": (
        ("epidemiologist", "district_health_officer"), lambda f: not f["chance"] and f["threshold_rule"] is not None),
    "Go through every level": (("epidemiologist",), lambda f: "levels" in f and f["chance"]),
    "None of them could be judged": (("epidemiologist",), lambda f: "levels" in f and not f["chance"]),
    "A level whose reached is null": (
        ("epidemiologist",), lambda f: f["chance"] and any(level["reached"] is None for level in f.get("levels", []))),
    "ordinal number followed by the word percentile": (("epidemiologist",), lambda f: _rule(f, "strategy") == "percentile"),
}


def _rule(facts, key):
    return (facts["threshold_rule"] or {}).get(key)


def _margin(facts):
    return (facts["chance"] or {}).get("margin")


def _entries(facts):
    return [entry for entry in [facts["chance"], *facts.get("levels", [])] if entry]


def _chances(facts):
    return {entry["percent"] for entry in _entries(facts)}


def _margins(facts):
    return {entry["margin"] for entry in _entries(facts)}


@pytest.mark.parametrize("example,audience", CASES)
def test_the_prompt_has_exactly_the_parts_that_apply(example, audience):
    facts, text = signal_facts(example, audience), prompt(example, audience)
    expected = {part for part, applies in PARTS.items() if applies(facts)}
    expected |= {part for part, (audiences, applies) in SOME_AUDIENCES_PARTS.items() if audience in audiences and applies(facts)}
    assert {part for part in [*PARTS, *SOME_AUDIENCES_PARTS] if part in text} == expected


@pytest.mark.parametrize("example,audience", CASES)
def test_only_the_caveats_that_apply_are_explained(example, audience):
    explained = re.findall(r"caveat (\w+):", prompt(example, audience))
    assert sorted(explained) == sorted(signal_facts(example, audience)["caveats"])


@pytest.mark.parametrize("audience", AUDIENCES)
def test_every_caveat_the_llm_sees_is_explained_and_no_other(audience):
    assert re.findall(r"caveat (\w+):", everything(audience)) == CAVEAT_CODES
    assert "zero" not in everything(audience).lower()


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_has_no_fact_and_no_example_value(audience):
    text = everything(audience)
    assert not re.search(r"\d", text)
    for name in ("Bokeo", "chapkit_simple_multistep_model", "monitor", "action level"):
        assert name not in text


@pytest.mark.parametrize("audience", ["epidemiologist", "district_health_officer"])
def test_the_method_is_not_described_beyond_the_facts(audience):
    """The percentile can be the middle one, and the number of standard deviations can be zero."""
    assert not re.search(r"high value|extra allowance", everything(audience))


@pytest.mark.parametrize("example,audience", CASES)
def test_a_section_description_can_be_copied_without_harm(example, audience):
    """14B copied "That an outbreak can still happen without a signal." under "What this does not show"."""
    structure = re.search(r"\{.*\}", prompt(example, audience).split("JSON structure:")[1]).group()
    bodies = " ".join(section["body"] for section in json.loads(structure)["sections"])
    assert not re.search(r"(?:^|[.:] )that\b", bodies, re.IGNORECASE)
    assert "do not" not in bodies  # an instruction there was copied too: it belongs in the rules


def test_the_decision_maker_is_told_to_leave_the_threshold_rule_out():
    assert "Leave out how the outbreak threshold was set and the years of past data" in everything("decision_maker")
    assert "method:" not in everything("decision_maker")


# ── the team's terms (the same rules as tests/facts/test_terms.py) ────────────

@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_uses_the_team_terms(audience):
    words = re.sub(r'"[^"\s]*"|\b\w+_\w+\b', " ", MODULES[audience].SYSTEM_PROMPT)
    avoided = [name for term in TERMS for name in term.get("avoid", [])]
    assert [p for p in [*REPLACED, *(rf"\b{re.escape(name)}\b" for name in avoided)] if re.search(p, words, re.IGNORECASE)] == []
