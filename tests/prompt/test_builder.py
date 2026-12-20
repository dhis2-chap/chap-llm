"""Tests for the prompt builder and the three evaluation system prompts."""

import json
import re

import pytest

from chap_llm.contracts.audience import AUDIENCES, SECTION_HEADINGS
from chap_llm.facts import build_evaluation_facts
from chap_llm.prompt import build_prompt
from tests.factories import make_result


def _prompts(audience, **kw):
    facts = build_evaluation_facts(make_result(**kw), audience)
    return facts, *build_prompt(facts, audience)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_user_prompt_roundtrips_to_facts(audience):
    facts, _, user = _prompts(audience)
    assert user.startswith("Facts:\n")
    assert json.loads(user.removeprefix("Facts:\n")) == facts


@pytest.mark.parametrize("audience", AUDIENCES)
def test_system_prompt_contains_no_facts_from_this_evaluation(audience):
    facts, system, _ = _prompts(audience, locations=("Vientiane", "Attapeu"))
    assert facts["metadata"]["model_name"] not in system
    assert "Vientiane" not in system and "Attapeu" not in system
    # no concrete metric values; the only numerals allowed are in the rules text
    assert not re.search(r"\b0\.\d{3}\b", system)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_system_prompt_states_core_rules(audience):
    _, system, _ = _prompts(audience)
    assert "Return only valid JSON" in system
    assert "Refer to locations only by the names given in the facts" in system
    assert "Use only numbers that appear in the facts" in system
    assert '"summary":' in system and '"sections":' in system
    assert '"caveats":' not in system  # code writes the caveats, the schema has no such key


@pytest.mark.parametrize("audience,headings", SECTION_HEADINGS["evaluation"].items())
def test_system_prompt_defines_audience_sections(audience, headings):
    _, system, _ = _prompts(audience)
    found = re.findall(r'"heading": "([^"]+)"', system)
    assert tuple(found) == headings  # the prompt and the output check share SECTION_HEADINGS


def test_every_caveat_code_the_facts_layer_can_emit_is_defined_in_the_prompt():
    scenarios = [
        dict(),
        dict(baseline_used=2, version=None),
        dict(tp=0, fn=0),                    # no_outbreaks
        dict(tp=2, fp=1, fn=1, tn=20),       # few_outbreaks
        dict(tn=0, fp=0),                    # no_non_outbreaks
        dict(tp=6, fp=1, fn=0, tn=2),        # few_non_outbreaks
        dict(n_evaluated=5, n_splits=1),     # small_evaluation_sample, few_splits
        dict(global_kw={"crps_norm": None}),  # accuracy_unclassified
    ]
    codes = set()
    for kw in scenarios:
        codes |= set(build_evaluation_facts(make_result(**kw), "epidemiologist")["caveats"])
    _, system, _ = _prompts("epidemiologist")
    assert len(codes) >= 11, codes
    assert {c for c in codes if c not in system} == set()


def test_decision_maker_prompt_forbids_metric_jargon():
    _, system, _ = _prompts("decision_maker")
    assert "Never explain or name technical metrics" in system


def test_system_prompts_differ_per_audience():
    systems = {a: _prompts(a)[1] for a in AUDIENCES}
    assert len(set(systems.values())) == 3


def test_audience_mismatch_raises():
    facts = build_evaluation_facts(make_result(), "epidemiologist")
    with pytest.raises(ValueError):
        build_prompt(facts, "decision_maker")


def test_unknown_audience_raises():
    facts = build_evaluation_facts(make_result(), "epidemiologist")
    with pytest.raises(ValueError):
        build_prompt(facts, "journalist")


def test_non_evaluation_facts_rejected():
    facts = build_evaluation_facts(make_result(), "epidemiologist") | {"result_type": "xai"}
    with pytest.raises(ValueError):
        build_prompt(facts, "epidemiologist")


@pytest.mark.parametrize("codes", [["no_such_code"], "backtest_only"])
def test_bad_caveat_codes_stop_before_the_llm_call(codes):
    facts = build_evaluation_facts(make_result(), "epidemiologist") | {"caveats": codes}
    with pytest.raises(ValueError):
        build_prompt(facts, "epidemiologist")


@pytest.mark.parametrize("audience", AUDIENCES)
def test_only_audiences_that_write_the_alert_policy_are_told_to(audience):
    from chap_llm.facts.caveats import POLICY_STATED_BY_CODE

    _, system, _ = _prompts(audience)
    told = "Always state the threshold strategy" in system
    assert told == (audience not in POLICY_STATED_BY_CODE)


def test_the_district_health_officer_limitations_still_ask_for_the_years_of_past_data():
    """It must not tell the model to leave out what the policy check asks for."""
    _, system, _ = _prompts("district_health_officer")
    assert "Do not repeat or reword the caveat codes" not in system
    assert "years of past data used and requested" in system


# The rules added after phi4-mini left out the baseline years and copied field names
# into the text. Each must reach exactly these audiences.
NEW_RULES = {
    '"The percentile threshold used 3 years of past data instead of the 10 requested."':
        {"epidemiologist", "district_health_officer"},
    # the decision maker's facts have no quantile, and code states its policy
    "Write quantile and exceedance_threshold as the decimals given in the facts":
        {"epidemiologist", "district_health_officer"},
    "Write plain, full sentences. Never copy field names or codes with underscores": set(AUDIENCES),
    'never write lists of "name: value" pairs': set(AUDIENCES),
    '"caught 4 of 6 outbreaks"': {"district_health_officer"},
}


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_examples_have_no_placeholders_a_model_could_copy(audience):
    _, system, _ = _prompts(audience)
    assert "<strategy>" not in system and "caught X of Y" not in system


@pytest.mark.parametrize("rule", NEW_RULES)
@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_new_wording_rules_reach_the_right_audiences(audience, rule):
    _, system, _ = _prompts(audience)
    flat = " ".join(system.split())  # the rules wrap over several lines
    assert (rule in flat) == (audience in NEW_RULES[rule])
