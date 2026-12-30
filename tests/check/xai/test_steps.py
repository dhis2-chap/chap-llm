"""Tests for the XAI check steps: good replies pass, and each damage is caught by the right step.

The facts are hand-made (``sample_facts.py``) from the ARCHITECTURE facts keys table,
since the facts lane is built in parallel.
"""

import json

import pytest

from chap_llm.check import check_reply
from chap_llm.check.checker import CHECK_STEPS
from chap_llm.check.parse import Explanation
from chap_llm.check.xai.causal import check_causal
from chap_llm.check.xai.certainty import check_certainty
from chap_llm.check.xai.drivers import check_directions, check_drivers, direction_in
from chap_llm.check.xai.raw_names import check_raw_names
from chap_llm.check.xai.steps import xai_check_steps
from chap_llm.facts.caveats import CAVEAT_MODULES
from tests.check.xai.replies import GOOD, failed, run_checks
from tests.check.xai.sample_facts import xai_facts

STEPS = ["numbers", "raw_names", "statuses", "names", "drivers", "directions", "causal", "certainty"]


def summary(text: str) -> Explanation:
    return Explanation(summary=text, sections=[])


MULTI = xai_facts("multistep")
MINI = xai_facts("minimalist")


def test_xai_is_registered_with_its_steps():
    assert CHECK_STEPS["xai"] is xai_check_steps


@pytest.mark.parametrize("example,audience", GOOD)
def test_good_replies_pass_every_step(example, audience):
    steps = run_checks(GOOD[(example, audience)], audience, xai_facts(example, audience))
    assert list(steps) == STEPS
    assert failed(steps) == [], steps


# ── one damage to a good reply, and the step that must catch it ──────────────

def damage(example, audience, old, new):
    text = GOOD[(example, audience)]
    assert old in text, f"the damage did not apply: {old!r}"
    return text.replace(old, new, 1)


# id: (example, audience, old, new, the step that must fail)
CAUGHT = {
    "number_not_in_facts": ("multistep", "epidemiologist", "R² of 0.17", "R² of 0.18", "numbers"),
    "r2_as_a_percentage": ("multistep", "epidemiologist", "R² of 0.17", "R² of 17%", "numbers"),
    # not 2 or 3: n_unreliable_inputs is 2, and 3 is a month in the periods (2012-03)
    "counted_drivers": ("minimalist", "epidemiologist", "these two drivers", "these 8 drivers", "numbers"),
    "wrong_period": ("multistep", "district_health_officer", "Cases in 2009-04 to 2010-12", "Cases in 2009-04 to 2011-12", "numbers"),
    "r2_for_an_audience_without_it": ("multistep", "district_health_officer", "only partial", "only partial (R² 0.17)", "numbers"),
    "chap_core_feature_name": ("multistep", "epidemiologist", "Cases in 2009-04 to 2010-12 pushed", "disease_cases_lag_0 pushed", "raw_names"),
    "segment_code": ("multistep", "epidemiologist", "older case history", "case history lag 1 to lag 9, that is", "raw_names"),
    "signed_weight": ("multistep", "epidemiologist", "Rainfall pushed the forecast down.", "Rainfall pushed the forecast down (-0.40).", "raw_names"),
    "coefficient": ("minimalist", "epidemiologist", "and it mattered most", "with a coefficient of 3.28", "raw_names"),
    "raw_input_name": ("minimalist", "district_health_officer", "Temperature pushed", "The mean_temperature input pushed", "statuses"),
    "invented_place": ("minimalist", "epidemiologist", "Rainfall also pushed the forecast down.", "Rainfall also pushed the forecast down in Luang Prabang.", "names"),
    "main_driver_left_out": ("minimalist", "decision_maker", "temperature and rainfall", "rainfall", "drivers"),
    "period_left_out": ("multistep", "decision_maker", "cases in 2009-04 to 2010-12", "recent cases", "drivers"),
    "invented_input": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed it down too. Humidity pushed it up.", "drivers"),
    "wrong_driver_called_largest": ("multistep", "epidemiologist", "Rainfall pushed the forecast down.", "Rainfall pushed the forecast down and mattered most.", "drivers"),
    "reversed_direction": ("multistep", "epidemiologist", "Rainfall pushed the forecast down.", "Rainfall pushed the forecast up.", "directions"),
    "reversed_in_a_while_clause": ("multistep", "epidemiologist", "while rainfall and temperature pushed it down", "while rainfall and temperature pushed it up", "directions"),
    "reversed_for_the_decision_maker": ("minimalist", "decision_maker", "was pushed down by", "was pushed up by", "directions"),
    "unreliable_input_given_a_direction": ("multistep", "epidemiologist", "Temperature also pushed the forecast down.", "Temperature also pushed the forecast down. Population pushed it up.", "directions"),
    "causes": ("minimalist", "epidemiologist", "Rainfall also pushed the forecast down.", "Rainfall also pushed the forecast down. Rainfall causes fewer outbreaks.", "causal"),
    "because_of_rainfall_outbreaks": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed it down too. Because of rainfall, outbreaks are less likely.", "causal"),
    "r2_left_out": ("minimalist", "epidemiologist", ", with a median R² of 0.95", "", "certainty"),
    "fit_contradicted": ("multistep", "decision_maker", "but the explanation is only partial", "and it is a good fit", "certainty"),
    # a general rule in the world: "more rain" is the input's level, which the facts do not give
    "general_rule": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed it down too. More rain means fewer cases.", "directions"),
}


@pytest.mark.parametrize("case", CAUGHT)
def test_each_damage_is_caught_by_its_step(case):
    example, audience, old, new, step = CAUGHT[case]
    steps = run_checks(damage(example, audience, old, new), audience, xai_facts(example, audience))
    assert step in failed(steps), steps


# Damages the check does NOT catch today, written down so the limits are known. The day
# one is caught, this test fails and the case moves to CAUGHT.
KNOWN_GAPS = {
    # a driver named without its period is not read, so its direction is not checked
    "reversed_without_the_period": ("multistep", "district_health_officer", "Cases in 2009-04 to 2010-12 pushed the forecast up.", "Cases in 2009-04 to 2010-12 were a driver. Recent cases pushed the forecast down."),
    # a reversed direction in a clause with mixed direction words is skipped
    "reversed_with_mixed_words": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall increased the forecast, lowering the chance of none."),
    # a causal claim with "drives", the word for the main drivers
    "drives_dengue": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed it down too. Rainfall drives dengue."),
    # a causal claim joined to a part about the forecast without a comma
    "claim_without_a_comma": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed the forecast down too and rainfall causes outbreaks."),
    # a part that points back to the forecast, with the disease in words not in the list
    "share_of_fever_cases": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed the forecast down too, and flooding caused a larger share of fever cases."),
    "illness_caused_by": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed the forecast down too, and illness caused by rainfall rose."),
    "the_drop_caused_cases": ("minimalist", "district_health_officer", "Rainfall pushed it down too.", "Rainfall pushed the forecast down too, and the drop caused fewer cases in Bokeo."),
    # a number written as a word
    "number_in_words": ("multistep", "epidemiologist", "The other 11 inputs", "The other twelve inputs"),
    # a reversed direction in a clause that also mentions a driver with the other direction
    # without its period ("past cases"): the clause is skipped, since it cannot be read
    "reversed_beside_a_driver_without_its_period": ("multistep", "district_health_officer", "Rainfall pushed it down.",
                                                    "Past cases and rainfall pushed the forecast up."),
    # "the former" or "the latter" is not read when the clause names drivers of both directions
    "reversed_with_the_former_beside_both_directions": ("multistep", "district_health_officer",
                                                        "Rainfall pushed it down.",
                                                        "Of cases in 2009-04 to 2010-12 and rainfall, the former "
                                                        "pushed it down."),
}


@pytest.mark.parametrize("case", KNOWN_GAPS)
def test_known_gaps_are_not_caught(case):
    example, audience, old, new = KNOWN_GAPS[case]
    steps = run_checks(damage(example, audience, old, new), audience, xai_facts(example, audience))
    assert failed(steps) == [], steps


# ── raw_names ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Recent cases (2009-04 to 2010-12) pushed the forecast up.",
    "The weights in all 5 runs agreed.",
    "Rainfall from 2010-01 to 2010-03 lagged behind.",
])
def test_raw_names_pass_plain_words(text):
    assert check_raw_names(summary(text), MULTI) == []


@pytest.mark.parametrize("text", [
    "disease_cases_lag_0 pushed the forecast up.",
    "rainfall_fut_2 pushed the forecast down.",
    "Cases at lag 0 pushed the forecast up.",
    "Rainfall (−0.40) pushed it down.",
    "Cases (+0.85) pushed it up.",
    "Rainfall had a weight of 0.40.",
])
def test_raw_names_catch_feature_names_and_weights(text):
    assert len(check_raw_names(summary(text), MULTI)) == 1


def test_a_negative_r2_from_the_facts_may_be_written_with_its_sign():
    facts = xai_facts("multistep") | {"surrogate_fit": {"status": "weak", "r2": -0.05}}
    assert check_raw_names(summary("The R² was -0.05."), facts) == []
    assert check_raw_names(summary("The R² was -0.07."), facts) != []


# ── drivers ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    # a plural may change, a period may be written with month names
    "Temperature and rainfall pushed the forecast down; case counts from April 2009 to December 2010 pushed it up.",
    "The most recent case history, from 2009-04 to 2010-12, pushed the forecast up. Rainfall and temperature pushed it down.",
])
def test_drivers_pass_when_every_main_driver_is_named(text):
    assert check_drivers(summary(text), MULTI) == []


def test_drivers_name_the_missing_driver_from_the_facts():
    problems = check_drivers(summary("Rainfall and temperature pushed the forecast down."), MULTI)
    assert problems == ["The reply does not name the main driver 'cases in 2009-04 to 2010-12' (with its period, if it has one)."]


def test_an_input_in_the_facts_is_not_invented():
    # humidity is in the epidemiologist's facts as a not-reliable input
    text = "Temperature and rainfall pushed it down, and humidity had no reliable effect."
    assert check_drivers(summary(text), MINI | {"unreliable_features": ["humidity"]}) == []


@pytest.mark.parametrize("text", [
    "Temperature and rainfall pushed it down. Humidity does not appear in this explanation.",  # no direction
    "Temperature and rainfall pushed it down. Humidity neither pushed it up nor down.",        # negated
])
def test_an_input_outside_the_facts_without_a_direction_is_left_to_the_other_steps(text):
    assert check_drivers(summary(text), xai_facts("minimalist", "district_health_officer")) == []


def test_the_first_driver_may_be_called_the_largest():
    text = "Cases in 2009-04 to 2010-12 mattered most. Rainfall and temperature pushed it down."
    assert check_drivers(summary(text), MULTI) == []


def test_most_recent_is_not_a_ranking():
    text = "Rainfall, the most recent cases in 2009-04 to 2010-12, and temperature were the drivers."
    assert check_drivers(summary(text), MULTI) == []


# ── directions ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("clause,direction", [
    ("Rainfall pushed the forecast down.", "down"),
    ("Recent cases raised the forecast.", "up"),
    ("Rainfall lowered the forecast.", "down"),
    ("Higher rainfall lowered the forecast.", "down"),    # "higher" is about the input
    ("Rainfall increased, which lowered the forecast.", None),  # mixed: not read
    ("Rainfall pushed it down, so a signal is less likely to be raised.", "down"),
    ("The 5 runs went up to 0.44.", None),
])
def test_direction_in(clause, direction):
    assert direction_in(clause) == direction


@pytest.mark.parametrize("text", [
    "Rainfall did not push the forecast up.",                                  # negated
    "Population flipped between pushing the forecast up and down.",            # instability, mixed
    "Population sometimes pushed it up.",                                      # instability word
    "Rainfall and cases in 2009-04 to 2010-12 moved the forecast down and up.",  # drivers with two directions
    "Recent cases pushed the forecast down.",                                  # no period: not read
])
def test_directions_skip_what_they_cannot_read_with_certainty(text):
    assert check_directions(summary(text), MULTI) == []


def test_directions_report_each_field_once():
    text = "Rainfall pushed the forecast up. Temperature pushed it up."
    assert check_directions(summary(text), MULTI) == ["summary: a main driver is given the opposite direction to the facts."]


# ── causal ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "This shows what the model relied on, not what causes outbreaks.",
    "These are not causal effects.",
    "It shows the model's reliance rather than the causes of dengue.",
    "The model's forecast of dengue was lower due to rainfall.",  # about the model: left to the prompt
])
def test_causal_passes_reliance_and_negated_cause(text):
    assert check_causal(summary(text), MULTI) == []


@pytest.mark.parametrize("text", [
    "Rainfall causes outbreaks.",
    "Low temperature caused fewer cases.",
    "Because of rainfall, outbreaks are less likely.",
    "Recent cases lead to more transmission.",
])
def test_causal_catches_a_causal_claim(text):
    assert len(check_causal(summary(text), MULTI)) == 1


# What code's caveats always say is not required from the reply (see certainty.py): a
# good reply without it passes, and check_reply still attaches the caveat.
# id: (example, audience, old, new, the caveat that says it)
NOT_REQUIRED = {
    "not_causal_left_out": ("minimalist", "district_health_officer", " This shows what the model relied on, not what causes outbreaks.", "", "not_causal"),
    "runs_left_out": ("minimalist", "district_health_officer", "All 5 runs agreed", "The runs agreed", "not_causal"),
    "weak_fit_not_said": ("multistep", "district_health_officer", ", but the explanation is only partial", "", "weak_surrogate_fit"),
    "no_driver_not_said": ("no_driver", "decision_maker", "No input stood out for the model's forecast for Bokeo, so it is", "For the model's forecast for Bokeo it is", "no_main_driver"),
}


@pytest.mark.parametrize("case", NOT_REQUIRED)
def test_what_the_caveats_say_is_not_required_from_the_reply(case):
    example, audience, old, new, caveat = NOT_REQUIRED[case]
    steps = run_checks(damage(example, audience, old, new), audience, xai_facts(example, audience))
    assert failed(steps) == [], steps
    assert caveat in xai_facts(example, audience)["caveats"]


# ── certainty ─────────────────────────────────────────────────────────────────

def test_the_decision_maker_need_not_give_runs_or_a_weak_fit():
    facts = xai_facts("multistep", "decision_maker")
    assert check_certainty(summary("Rainfall pushed it down."), facts, "decision_maker") == []


@pytest.mark.parametrize("text", ["The explanation is accurate.", "The explanation is accurate because the fit is good."])
def test_the_explanation_is_never_called_accurate(text):
    assert check_certainty(summary(text), xai_facts("minimalist", "decision_maker"), "decision_maker") != []


def test_the_epidemiologist_must_give_the_r2():
    problems = check_certainty(summary("Rainfall pushed it down."), MULTI, "epidemiologist")
    assert problems == ["The reply does not give the R² of the fit (0.17)."]


@pytest.mark.parametrize("example,text,ok", [
    ("multistep", "It is not a good fit, so the explanation is partial.", True),
    ("multistep", "It is a close fit.", False),
    ("minimalist", "It is a weak fit.", False),
    ("minimalist", "It is not a weak fit.", True),
    # the adjective after "fit", and the prompt's own meaning of a good fit
    ("multistep", "The fit is good.", False),
    ("multistep", "The simple summary closely matched what the model did around this forecast.", False),
    ("minimalist", "The fit is weak.", False),
    ("minimalist", "The fit is good: the simple summary closely matched what the model did around this forecast.", True),
    ("multistep", "The fit is weak, so the explanation is only partial.", True),
    ("multistep", "The fit is weak, so the simple summary less closely matched what the model did around this forecast.", True),
    ("multistep", "The simple summary only partly closely matched what the model did.", True),
    # a general rule, not this fit
    ("minimalist", "When the fit is weak, the summary misses much of what the model did; here the R² is 0.95.", True),
])
def test_the_fit_is_not_contradicted(example, text, ok):
    facts = xai_facts(example, "decision_maker")
    assert (check_certainty(summary(text), facts, "decision_maker") == []) == ok


# ── end to end, once the facts lane registers its caveat sentences ────────────

@pytest.mark.skipif("xai" not in CAVEAT_MODULES, reason="facts/xai/caveats.py is not registered yet (facts lane)")
@pytest.mark.parametrize("example,audience", GOOD)
def test_check_reply_passes_the_good_replies_and_attaches_caveats(example, audience):
    facts = xai_facts(example, audience)
    result = check_reply(GOOD[(example, audience)], audience, facts, result_type="xai")
    assert result.status == "ok", result.problems
    assert {c.code for c in result.caveats} >= set(facts["caveats"])


@pytest.mark.skipif("xai" not in CAVEAT_MODULES, reason="facts/xai/caveats.py is not registered yet (facts lane)")
def test_check_reply_reports_the_failed_xai_steps():
    text = damage("multistep", "epidemiologist", "Rainfall pushed the forecast down.", "Rainfall pushed the forecast up.")
    result = check_reply(text, "epidemiologist", MULTI, result_type="xai")
    assert result.status == "failed" and result.failed_steps == ["directions"]


def test_the_reply_shape_is_checked_per_audience():
    text = json.dumps({"summary": "Fine.", "sections": [{"heading": "Accuracy", "body": "x"}]})
    assert "parse" in run_checks(text, "district_health_officer", xai_facts("minimalist", "district_health_officer"))


# ── review fixes (PR 22) ──────────────────────────────────────────────────────

from chap_llm.check.xai.text import Input, main_drivers  # noqa: E402
from chap_llm.prompt.builder import SYSTEM_PROMPTS  # noqa: E402


def test_a_negative_r2_written_with_its_sign_passes_the_numbers_step():
    facts = xai_facts("multistep") | {"surrogate_fit": {"status": "weak", "r2": -0.05}}
    steps = xai_check_steps(summary("The median R² was -0.05."), facts, "epidemiologist")
    assert steps["numbers"] == []
    assert xai_check_steps(summary("The median R² was -0.07."), facts, "epidemiologist")["numbers"] != []


@pytest.mark.parametrize("audience", ["epidemiologist", "district_health_officer", "decision_maker"])
def test_the_prompt_states_no_weak_fit_cut_off(audience):
    assert "0.5" not in SYSTEM_PROMPTS[("xai", audience)]


@pytest.mark.parametrize("text", [
    "This is a non-causal explanation of the forecast.",
    "It shows what the model relied on, which is different from what causes outbreaks.",
    "Unlike a study of causes, this only shows what the model relied on.",
])
def test_contrast_wording_is_not_a_causal_claim(text):
    assert check_causal(summary(text), MULTI) == []


QUARTERS = xai_facts("minimalist") | {"main_drivers": [
    {"name": "cases in 2011-07 to 2011-09", "direction": "up"},
    {"name": "cases in 2011-10 to 2011-12", "direction": "down"},
], "unreliable_features": ["cases in 2011-04 to 2011-06", "population"]}


def test_a_driver_is_named_only_with_its_own_months():
    problems = check_drivers(summary("Cases in 2011-07 to 2011-09 pushed the forecast up."), QUARTERS)
    assert problems == ["The reply does not name the main driver 'cases in 2011-10 to 2011-12' (with its period, if it has one)."]


def test_a_reversed_driver_in_the_same_year_is_caught():
    text = "Cases in 2011-10 to 2011-12 pushed the forecast up."
    assert check_directions(summary(text), QUARTERS) == [
        "summary: a main driver is given the opposite direction to the facts."
    ]


def test_month_names_still_name_the_period():
    assert Input.from_name("cases in 2009-04 to 2010-12").named_in("case counts from April 2009 to December 2010")


def test_a_qualifier_is_kept_when_two_inputs_differ_only_by_it():
    facts = xai_facts("minimalist") | {"main_drivers": [
        {"name": "maximum temperature", "direction": "up"},
        {"name": "minimum temperature", "direction": "down"},
    ]}
    maximum, minimum = main_drivers(facts)
    assert maximum.named_in("Maximum temperature pushed it up.")
    assert not minimum.named_in("Maximum temperature pushed it up.")
    # a qualifier in the facts' name is never dropped: the facts layer keeps one only when
    # another input needs it, and that input may be missing from these facts
    assert not Input.from_name("mean temperature").named_in("Temperature pushed it down.")
    assert not Input.from_name("mean temperature").named_in("Max temperature pushed it down.")


def test_a_name_without_an_ordinal_is_not_named_by_an_ordinal_one():
    recent = Input.from_name("cases, most recent period")
    second = Input.from_name("cases, 2nd most recent period")
    assert second.named_in("Cases, 2nd most recent period, pushed it up.")
    assert not recent.named_in("Cases, 2nd most recent period, pushed it up.")
    assert recent.named_in("Cases in the most recent period pushed it up.")


def test_a_not_reliable_input_next_to_a_main_driver_is_caught():
    text = "Rainfall and population pushed the forecast down."
    assert check_directions(summary(text), MINI) == [
        "summary: an input whose effect the facts call not reliable is given a direction."
    ]


@pytest.mark.parametrize("audience", ["epidemiologist", "district_health_officer"])
def test_the_prompt_asks_for_agreement_only_when_there_are_drivers(audience):
    prompt = " ".join(SYSTEM_PROMPTS[("xai", audience)].split())
    assert "if there are main drivers and more than one run, that every run agreed on them" in prompt


def test_a_direction_word_before_the_forecast_location_is_not_an_invented_place():
    facts = xai_facts("minimalist")
    steps = xai_check_steps(summary("In Northern Bokeo, rainfall pushed the forecast down."), facts, "epidemiologist")
    assert steps["names"] == []


# ── PR 23 review: forecast periods, period formats ───────────────────────────

FUTURE = xai_facts("minimalist") | {"main_drivers": [
    {"name": "rainfall in forecast period 2", "direction": "up", "declared_by_model": None},
    {"name": "rainfall in forecast period 3", "direction": "down", "declared_by_model": None},
], "unreliable_features": ["rainfall in forecast period 1"]}


def test_forecast_periods_of_one_input_are_told_apart():
    right = "Rainfall in forecast period 2 pushed the forecast up. Rainfall in forecast period 3 pushed it down."
    assert check_drivers(summary(right), FUTURE) == []
    assert check_directions(summary(right), FUTURE) == []
    reversed_one = "Rainfall in forecast period 3 pushed the forecast up."
    assert check_directions(summary(reversed_one), FUTURE) != []
    assert any("forecast period 2" in p for p in check_drivers(summary(reversed_one), FUTURE))
    assert check_directions(summary("Rainfall in forecast period 1 pushed it up."), FUTURE) != []


def test_a_list_of_forecast_periods_names_each():
    assert Input.from_name("rainfall in forecast period 3").named_in("rainfall in forecast periods 2 and 3")


@pytest.mark.parametrize("first,other", [
    ("cases in 2024-S03 to 2024-S20", "cases in 2024-S21 to 2024-S40"),
    ("cases in 2024-01-05 to 2024-02-10", "cases in 2024-02-11 to 2024-03-20"),
])
def test_sunday_weeks_and_days_are_periods(first, other):
    assert Input.from_name(first).named_in(f"{first.capitalize()} pushed it up.")
    assert not Input.from_name(first).named_in(f"{other.capitalize()} pushed it up.")


# ── realistic sentences: correct ones must pass, wrong ones must fail ────────
# The check may miss a problem, but must never reject a correct reply. Each fix to the
# reading of free text gets a row here, so a later fix cannot undo an earlier one.

MINI_DHO = xai_facts("minimalist", "district_health_officer")
MULTI_DHO = xai_facts("multistep", "district_health_officer")
TWO_TEMPERATURES = xai_facts("minimalist", "district_health_officer") | {"main_drivers": [
    {"name": "mean temperature", "direction": "up"},
    {"name": "temperature", "direction": "down"},
]}
PERIOD_TEMPERATURES = xai_facts("minimalist", "district_health_officer") | {"main_drivers": [
    {"name": "temperature in 2009-04 to 2010-12", "direction": "up"},
    {"name": "mean temperature in 2011-01 to 2011-03", "direction": "down"},
]}
NUMBERED = xai_facts("minimalist", "district_health_officer") | {"main_drivers": [
    {"name": "soil moisture", "direction": "up"},
    {"name": "soil moisture (2)", "direction": "down"},
]}
PERIODS_2_TO_4 = xai_facts("minimalist", "district_health_officer") | {
    "forecast": {"location": "Bokeo", "horizon": 4},
    "main_drivers": [{"name": f"rainfall in forecast period {i}", "direction": "up"} for i in (2, 3, 4)],
}
NO_DRIVER = xai_facts("no_driver", "district_health_officer")

# id: (facts, text)
CORRECT = {
    "showed_up_as_a_driver": (MINI_DHO, "Temperature showed up as a driver in every run. Rainfall and temperature pushed it down."),
    "picked_up": (MINI_DHO, "The model picked up rainfall and temperature; both pushed the forecast down."),
    "population_of_the_place": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed the forecast up for the population of Bokeo. Rainfall and temperature pushed it down."),
    "winds_down": (MINI_DHO, "Temperature and rainfall pushed the forecast down as the season winds down."),
    "signal_raised_elsewhere": (MINI_DHO, "Rainfall and temperature pushed it down, so a signal is less likely to be raised."),
    "a_longer_name": (TWO_TEMPERATURES, "Mean temperature pushed the forecast up. Temperature pushed it down."),
    "a_numbered_name": (NUMBERED, "Soil moisture pushed the forecast up. Soil moisture (2) pushed it down."),
    "a_range_of_forecast_periods": (PERIODS_2_TO_4, "Rainfall in forecast periods 2 to 4 pushed the forecast up."),
    "could_not_contracted": (NO_DRIVER, "The explanation couldn't show that any input clearly drove this forecast."),
    "was_not_contracted": (NO_DRIVER, "It wasn't possible to identify any input that clearly drove this forecast."),
    "nothing": (NO_DRIVER, "Nothing clearly drove this forecast."),
    "no_variable": (NO_DRIVER, "No single variable stood out."),
    # 32b, eval 2026-12-29 (FINDINGS section 27): the clause split cut the names off "the former"
    "the_former_and_the_latter": (MULTI_DHO, "The model relied on cases from 2009-04 to 2010-12 and temperature to drive "
                                  "this forecast, with the former pushing the forecast up and the latter pushing it "
                                  "down. Rainfall pushed it down."),
    # 32b, same run: "past cases" (no period) is the driver with the other direction in the same clause
    "a_driver_without_its_period_beside_another": (MULTI_DHO, "The model leaned on past cases and temperature, with past "
                                                   "cases pushing the forecast up and temperature pushing it down. Cases "
                                                   "in 2009-04 to 2010-12 pushed it up. Rainfall pushed it down."),
}

# id: (facts, text, the step that must fail)
WRONG = {
    "both_reversed": (MINI_DHO, "Temperature and rainfall both pushed the forecast up.", "directions"),
    "raised_with_a_signal": (MINI_DHO, "Rainfall raised the forecast, making a signal more likely. Temperature pushed it down.", "directions"),
    "changed_reversed": (MINI_DHO, "Rainfall changed the forecast upward. Temperature pushed it down.", "directions"),
    "a_longer_name_does_not_name_the_shorter": (TWO_TEMPERATURES, "Mean temperature pushed the forecast up.", "drivers"),
    "the_shorter_reversed": (TWO_TEMPERATURES, "Mean temperature pushed the forecast up. Temperature pushed it up.", "directions"),
    "the_number_missing": (NUMBERED, "Soil moisture pushed the forecast up.", "drivers"),
    "population_given_a_direction": (MINI_DHO, "Rainfall and temperature pushed it down. Population pushed it up.", "drivers"),
    "pushed_up_by_wind": (MINI_DHO, "Rainfall and temperature pushed it down. The forecast was pushed up by wind.", "drivers"),
    "a_range_missing_a_period": (PERIODS_2_TO_4, "Rainfall in forecast periods 2 and 4 pushed the forecast up.", "drivers"),
    # still caught: the clause mentions only drivers with one direction, with or without a period
    "reversed_beside_a_driver_of_the_same_direction": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. Past rainfall "
                                                       "and temperature pushed the forecast up.", "directions"),
    # "cases" for the forecast target is not a mention of the past-cases driver
    "reversed_beside_the_predicted_cases": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. Rainfall pushed "
                                            "the predicted cases up.", "directions"),
    "reversed_beside_the_predicted_cases_passive": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. The "
                                                    "predicted cases were pushed up by rainfall.", "directions"),
    "reversed_beside_the_forecast_of_cases": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. The forecast of "
                                              "cases was pushed up by rainfall.", "directions"),
    "reversed_beside_dengue_cases": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. Rainfall, which tracks "
                                     "dengue cases, pushed the forecast up.", "directions"),
    "reversed_in_any_case": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. In any case, rainfall pushed it "
                             "up.", "directions"),
    # "the former" is read when every driver the clause names has the same direction
    "reversed_with_the_former": (MULTI_DHO, "Of rainfall and temperature, the former pushed it up.", "directions"),
    "reversed_the_latter_more_strongly": (MULTI_DHO, "Rainfall and temperature, the latter more strongly, pushed the "
                                          "forecast up.", "directions"),
    # "the latter" about time points back to no driver
    "reversed_in_the_latter_half": (MULTI_DHO, "Rainfall in the latter half of 2010 pushed the forecast up.",
                                    "directions"),
    # "in previous cases": instances, not the past-cases driver
    "reversed_in_previous_cases": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. In previous cases, rainfall "
                                   "pushed the forecast up.", "directions"),
    "reversed_as_in_past_cases": (MULTI_DHO, "Cases in 2009-04 to 2010-12 pushed it up. As in past cases, rainfall "
                                  "pushed the forecast up.", "directions"),
    # "mean temperature" is another input, not a mention of "temperature", with periods too
    "reversed_longer_name_with_periods": (PERIOD_TEMPERATURES, "Temperature in 2009-04 to 2010-12 pushed it up. Mean "
                                          "temperature in 2011-01 to 2011-03 pushed the forecast up.", "directions"),
    "reversed_longer_name": (TWO_TEMPERATURES, "Mean temperature pushed the forecast down. Temperature pushed it down.",
                             "directions"),
    # "the former" skips only the direction: an input that is not in the facts still fails
    "invented_input_with_the_former": (MINI_DHO, "Rainfall and temperature pushed it down. Of humidity and wind, the "
                                       "former pushed the forecast up.", "drivers"),
    "direction_without_a_driver_with_the_latter": (NO_DRIVER, "Of rainfall and temperature, the latter pushed it "
                                                   "down.", "drivers"),
}


@pytest.mark.parametrize("case", CORRECT)
def test_correct_sentences_pass(case):
    facts, text = CORRECT[case]
    assert check_drivers(summary(text), facts) == []
    assert check_directions(summary(text), facts) == []


@pytest.mark.parametrize("case", WRONG)
def test_wrong_sentences_fail(case):
    facts, text, step = WRONG[case]
    check = {"drivers": check_drivers, "directions": check_directions}[step]
    assert check(summary(text), facts) != []


@pytest.mark.parametrize("unreliable,driver", [("temperature", "mean temperature"), ("soil moisture", "soil moisture (2)")])
def test_a_longer_driver_name_is_not_a_not_reliable_input(unreliable, driver):
    facts = xai_facts("minimalist") | {"main_drivers": [{"name": driver, "direction": "up"}], "unreliable_features": [unreliable]}
    assert check_directions(summary(f"{driver.capitalize()} pushed the forecast up."), facts) == []


def test_a_range_of_forecast_periods_names_every_step():
    assert Input.from_name("rainfall in forecast period 3").named_in("Rainfall in forecast periods 2 to 4 pushed it up.")
    assert not Input.from_name("rainfall in forecast period 3").named_in("Rainfall in forecast periods 2 and 4 pushed it up.")


# second high review: rows for the other steps that read free text
CORRECT_MORE = {
    "held_up_over_the_runs": (MULTI, "The direction of rainfall and temperature held up across all 5 runs."),
    "kept_up": (MINI_DHO, "Rainfall and temperature kept up their effect in every run, and both pushed it down."),
    "trust_reduced": (MULTI, "The weak fit reduces how far cases in 2009-04 to 2010-12 can be trusted."),
    "confidence_lowered": (MINI_DHO, "The weak fit lowers confidence in rainfall and temperature."),
}


@pytest.mark.parametrize("case", CORRECT_MORE)
def test_more_correct_sentences_pass(case):
    facts, text = CORRECT_MORE[case]
    assert check_drivers(summary(text + " Rainfall and temperature pushed the forecast down. "
                                        "Cases in 2009-04 to 2010-12 pushed it up."), facts) == []
    assert check_directions(summary(text), facts) == []


def test_a_reversed_direction_next_to_trust_wording_is_still_caught():
    assert check_directions(summary("Rainfall pushed the forecast up."), MINI_DHO) != []


@pytest.mark.parametrize("text", [
    "This tells us what the model relied on and says nothing about what causes outbreaks.",
    "It shows what the model relied on, as opposed to what causes dengue.",
    "Causal conclusions need other methods; this shows only what the model relied on.",
])
def test_natural_not_causal_sentences_pass(text):
    assert check_causal(summary(text), MINI) == []


@pytest.mark.parametrize("text", [
    "Rainfall causes outbreaks.",
    "Causal conclusions are clear: rainfall causes dengue.",
])
def test_a_causal_claim_is_still_caught(text):
    assert check_causal(summary(text), MINI) != []


def test_a_huge_range_of_forecast_periods_does_not_hang():
    from chap_llm.check.xai.text import forecast_steps
    assert forecast_steps("rainfall in forecast periods 1 to 999999999") == {"1", "999999999"}
    assert not Input.from_name("rainfall in forecast period 3").named_in("Rainfall in forecast periods 1 to 999999999 pushed it up.")


# third high review: rows for the nine false failures
NO_DRIVER_DM = xai_facts("no_driver", "decision_maker")
NO_DRIVER_EPI = xai_facts("no_driver")
CORRECT_THIRD = {
    "population_of_a_place_epidemiologist": (MINI, "For the population of Bokeo, temperature and rainfall pushed the forecast down."),
    "population_of_a_place_as_subject": (MINI_DHO, "The forecast for the population of Bokeo was pushed down by temperature and rainfall."),
    "abbreviated_months": (MULTI_DHO, "Cases in Apr. 2009 to Dec. 2010 pushed the forecast up. Rainfall and temperature pushed it down."),
    "unclear_which_input": (NO_DRIVER_DM, "For Bokeo, it is unclear which input drove the forecast; the explanation is only partial."),
}


@pytest.mark.parametrize("case", CORRECT_THIRD)
def test_third_review_correct_sentences_pass(case):
    facts, text = CORRECT_THIRD[case]
    assert check_drivers(summary(text), facts) == []
    assert check_directions(summary(text), facts) == []


def test_population_given_a_direction_is_still_caught():
    assert check_directions(summary("Population pushed the forecast up."), MINI) != []
    assert check_drivers(summary("Rainfall and temperature pushed it down. Population pushed it up."), MINI_DHO) != []


@pytest.mark.parametrize("text", [
    "Establishing causation would require a different study design.",
    "Any causal effect of rainfall on dengue would have to be tested separately.",
    "That makes an outbreak signal less likely to be triggered.",
])
def test_causal_methods_and_the_signal_are_not_causal_claims(text):
    assert check_causal(summary(text), MINI) == []


@pytest.mark.parametrize("text", ["Rainfall causes outbreaks.", "Rainfall triggered the outbreak."])
def test_causal_claims_are_still_caught(text):
    assert check_causal(summary(text), MINI) != []


def test_a_close_match_of_the_runs_is_not_a_good_fit():
    text = "The 5 runs were a close match on these drivers, but the explanation is only partial."
    assert check_certainty(summary(text), MULTI_DHO, "district_health_officer") == []
    assert check_certainty(summary("It is a close fit."), MULTI_DHO, "district_health_officer") != []


@pytest.mark.parametrize("symbol", ["R^2", "R2", "r-squared", "R²"])
def test_the_r2_symbol_is_not_read_as_a_number(symbol):
    steps = xai_check_steps(summary(f"The median {symbol} of 0.13 is weak."), NO_DRIVER_EPI, "epidemiologist")
    assert steps["numbers"] == [], steps


def test_the_run_count_is_not_required():
    facts = MINI_DHO | {"n_seeds": 1}
    assert check_certainty(summary("The explanation was worked out one time only."), facts, "district_health_officer") == []


# fourth high review: wrong claims are found by their shape, not by a list of denials
@pytest.mark.parametrize("text", [
    "Inferring causation from these weights is invalid.",
    "A causal interpretation would be unwarranted.",
    "Interpreting them causally would overstate them.",
    "Whether rainfall leads to outbreaks is a separate question.",
    "Causal conclusions need other methods.",
    "The causes of dengue are not shown here.",
    "This says what the model used; what causes outbreaks is another matter.",
])
def test_talk_about_causation_is_not_a_causal_claim(text):
    assert check_causal(summary(text), MULTI) == []


@pytest.mark.parametrize("text", [
    "Rainfall is a cause of outbreaks.",
    "Rainfall has a causal effect on dengue.",
    "Temperature is causally linked to transmission.",
    "Heavy rain caused the outbreak.",
])
def test_the_shape_of_a_causal_claim_is_caught(text):
    assert check_causal(summary(text), MULTI) != []


@pytest.mark.parametrize("example,text", [
    ("multistep", "The explanation is only partial, since the fit is weak; a good fit would be needed to show more."),
    ("minimalist", "The R² of 0.95 is a good fit; a weak fit would have meant the explanation is only partial."),
    ("multistep", "Without a close fit, the explanation is only partial."),
])
def test_a_hypothetical_fit_is_not_a_contradiction(example, text):
    assert check_certainty(summary(text), xai_facts(example, "decision_maker"), "decision_maker") == []


# fifth high review: a not-reliable input only counts as what moves the forecast
@pytest.mark.parametrize("text", [
    "Rainfall pushed the forecast down, and humidity carried little weight.",
    "Temperature pushed it down, with population among the inputs that had no reliable effect.",
])
def test_a_not_reliable_input_named_without_a_direction_passes(text):
    assert check_directions(summary(text), MULTI) == []


@pytest.mark.parametrize("text", [
    "Rainfall and population pushed the forecast down.",
    "Rainfall pushed the forecast down, and population pushed it down as well.",
    "The forecast was pushed up by population.",
])
def test_a_not_reliable_input_moving_the_forecast_is_caught(text):
    assert check_directions(summary(text), MULTI) == [
        "summary: an input whose effect the facts call not reliable is given a direction."
    ]


@pytest.mark.parametrize("text", [
    "This shows what the model relied on; it says little about what drives dengue.",
    "Rainfall drove down expected dengue cases.",
    "It does not show which leads to outbreaks.",
    "It is unclear what leads to outbreaks here.",
])
def test_what_drives_or_leads_to_is_not_a_causal_claim(text):
    assert check_causal(summary(text), MINI) == []


def test_a_world_link_is_still_caught():
    assert check_causal(summary("Rainfall leads to outbreaks."), MINI) != []
    assert check_causal(summary("Because of rainfall, outbreaks are less likely."), MINI) != []


# sixth high review
@pytest.mark.parametrize("text", [
    "Recent cases raised the forecast, causing a higher forecast for Bokeo.",
    "The partial explanation is caused by the model reacting to combinations of inputs.",
    "Due to the weak fit, only part of how dengue is predicted here is shown.",
])
def test_a_cause_in_the_model_is_not_a_causal_claim(text):
    assert check_causal(summary(text), MULTI) == []


# a claim about the world next to a statement about the forecast (found 2026-12-24, CLIM-2376)
@pytest.mark.parametrize("text", [
    "Rainfall causes outbreaks in Bokeo, and temperature pushed the forecast down.",
    "Temperature pushed the forecast down, but rainfall causes outbreaks.",
    "Rainfall mattered most for the forecast, and that causes outbreaks.",
    "The model relied on rainfall; rainfall causes dengue.",
    "Because of rainfall, outbreaks are less likely, while temperature pushed the forecast down.",
    "Rainfall leads to outbreaks in Bokeo, and the model relied on it.",
    "Rainfall raised the forecast, causing outbreaks in Bokeo.",
    "Rainfall raised the forecast, and caused dengue outbreaks in Bokeo.",
    "Rainfall raised the forecast, which leads to more dengue transmission.",
    "Temperature pushed the forecast down, and rainfall causes more cases.",
    "Rainfall raised the forecast, and also caused a higher number of cases.",
    "Rainfall raised the forecast, then rainfall causes outbreaks.",
    "Rainfall raised the forecast, and rainfall causes illness.",
    "Rainfall raised the forecast, and rainfall is a cause of fever.",
    "Rainfall raised the forecast, and rainfall caused the rise in dengue.",
    "Rainfall is high in Bokeo, which causes outbreaks.",
])
def test_a_causal_claim_beside_a_statement_about_the_forecast_is_caught(text):
    assert check_causal(summary(text), MINI) != []


@pytest.mark.parametrize("text", [
    "Temperature pushed the forecast down, causing a lower forecast for Bokeo.",
    "Recent cases mattered most, and they caused the higher forecast.",
    "Rainfall pushed the forecast down, which led to a lower predicted number of cases.",
    "Rainfall pushed the forecast down, and this is what the model relied on, not what causes outbreaks.",
    "Rainfall raised the forecast, but recent cases caused most of the rise.",
    "Rainfall caused the forecast to rise, while humidity caused it to fall.",
    "Rainfall pushed the forecast up, though recent cases caused a larger share.",
    "Rainfall raised the forecast, and also caused most of the rise.",
    "Rainfall raised the forecast, which leads to a higher outbreak signal.",
    "Rainfall raised the forecast, but cases in 2009-04 to 2010-12 caused most of the rise.",
    "Rainfall raised the forecast, and lagged cases caused most of the rise.",
    "The forecast rose, caused mainly by rainfall.",
    "Because of past dengue outbreaks and heavy rainfall, the model forecasts more cases.",
    "Due to dengue outbreaks in 2009 and 2010, the forecast is high.",
    "Rainfall caused both the rise and the fall of the forecast.",
    "Recent cases caused so much of the forecast that rainfall mattered little.",
])
def test_a_cause_in_the_model_after_a_joining_word_is_not_a_causal_claim(text):
    assert check_causal(summary(text), MINI) == []


@pytest.mark.parametrize("text", [
    "Population carried a small share compared with the main drivers, which pushed the forecast down.",
    "Humidity and population mattered little next to the drivers that lowered it.",
])
def test_the_noun_drivers_is_not_a_moving_verb(text):
    assert check_directions(summary(text), MULTI) == []


def test_a_name_after_an_ordinal_is_named():
    text = "The 1st, cases in 2009-04 to 2010-12, pushed the forecast up. Rainfall and temperature pushed it down."
    assert check_drivers(summary(text), xai_facts("multistep", "decision_maker")) == []


# seventh high review
SEGMENT_AND_WHOLE = xai_facts("minimalist") | {
    "main_drivers": [{"name": "rainfall in 2009-04 to 2010-12", "direction": "up"}],
    "unreliable_features": ["rainfall"],
}
RECENT_AND_WHOLE = xai_facts("minimalist") | {
    "main_drivers": [{"name": "temperature, most recent period", "direction": "down"}],
    "unreliable_features": ["temperature"],
}


@pytest.mark.parametrize("facts,text", [
    (SEGMENT_AND_WHOLE, "Rainfall from 2009-04 to 2010-12 pushed the forecast up."),
    (SEGMENT_AND_WHOLE, "Rainfall from April 2009 to December 2010 pushed the forecast up."),
    (RECENT_AND_WHOLE, "Temperature in the most recent period pushed the forecast down."),
])
def test_a_longer_name_in_other_words_is_not_its_shorter_input(facts, text):
    assert check_directions(summary(text), facts) == []
    assert check_drivers(summary(text), facts) == []


def test_the_shorter_input_given_a_direction_is_still_caught():
    text = "Rainfall from 2009-04 to 2010-12 pushed the forecast up. Rainfall pushed it up overall."
    assert check_directions(summary(text), SEGMENT_AND_WHOLE) != []


@pytest.mark.parametrize("text", ["Possible causes of outbreaks need separate study.", "Causes of dengue are outside its scope."])
def test_causes_as_a_noun_is_not_a_causal_claim(text):
    assert check_causal(summary(text), MULTI) == []


@pytest.mark.parametrize("text", ["Rainfall, unlike humidity, pushed the forecast down.", "Rainfall pushed it down rather than humidity."])
def test_a_contrasted_input_is_not_given_a_direction(text):
    assert check_directions(summary(text), MULTI) == []


def test_a_contrast_does_not_hide_a_reversed_driver():
    assert check_directions(summary("Rainfall, unlike humidity, pushed the forecast up."), MULTI) != []


def test_a_contrasted_fit_is_not_a_contradiction():
    text = "Unlike a close fit, this weak fit means the explanation is partial."
    assert check_certainty(summary(text), MULTI_DHO, "district_health_officer") == []


@pytest.mark.parametrize("text", [
    "Rainfall was not the largest driver.",
    "Rainfall also pushed the forecast down, and for the most part the runs agreed.",
])
def test_a_negated_or_loose_ranking_is_not_a_ranking(text):
    assert not any("called the largest" in p for p in check_drivers(summary(text), MULTI))


def test_a_later_driver_called_the_largest_is_still_caught():
    assert any("called the largest" in p for p in check_drivers(summary("Rainfall had the most weight."), MULTI))


# eighth high review
@pytest.mark.parametrize("text", [
    "It is unclear whether humidity raised the forecast.",
    "Population had too small a share to say if it pushed the forecast up.",
])
def test_a_hedged_not_reliable_input_is_not_given_a_direction(text):
    assert check_directions(summary(text), MULTI) == []


@pytest.mark.parametrize("text", [
    "Correlated inputs can lead to spurious attributions in dengue models.",
    "Because of the small sample of perturbations, LIME may misattribute dengue drivers.",
    "Use this alongside other evidence on dengue, because of the method's limits.",
])
def test_the_method_s_limits_are_not_a_causal_claim(text):
    assert check_causal(summary(text), MINI) == []


@pytest.mark.parametrize("text", ["An R² of 0.17 is far from a good fit.", "An R² of 0.17 falls short of a good fit."])
def test_falling_short_of_a_good_fit_is_not_a_contradiction(text):
    assert check_certainty(summary(text), MULTI, "epidemiologist") == []


def test_a_good_fit_stated_is_still_caught():
    assert check_certainty(summary("An R² of 0.17 is a good fit."), MULTI, "epidemiologist") != []


# ninth high review
@pytest.mark.parametrize("drivers,unreliable,text", [
    ([("rainfall in forecast period 2", "up"), ("temperature in forecast period 3", "up")], "rainfall in forecast period 3",
     "Rainfall in forecast period 2 and temperature in forecast period 3 pushed the forecast up."),
    ([("cases in 2007-01 to 2009-03", "up"), ("rainfall in 2009-04 to 2010-12", "up")], "rainfall in 2007-01 to 2009-03",
     "Cases in 2007-01 to 2009-03 and rainfall in 2009-04 to 2010-12 both pushed it up."),
    ([("cases, most recent period", "up"), ("rainfall, 2nd most recent period", "up")], "rainfall, most recent period",
     "Cases, most recent period, and rainfall, 2nd most recent period, pushed it up."),
])
def test_a_not_reliable_input_does_not_borrow_another_name_s_period(drivers, unreliable, text):
    facts = xai_facts("minimalist") | {
        "forecast": {"location": "Bokeo", "horizon": 3},
        "main_drivers": [{"name": n, "direction": d} for n, d in drivers],
        "unreliable_features": [unreliable],
    }
    assert check_directions(summary(text), facts) == []


def test_a_not_reliable_period_named_itself_is_still_caught():
    facts = xai_facts("minimalist") | {
        "forecast": {"location": "Bokeo", "horizon": 3},
        "main_drivers": [{"name": "rainfall in forecast period 2", "direction": "up"}],
        "unreliable_features": ["rainfall in forecast period 3"],
    }
    assert check_directions(summary("Rainfall in forecast period 3 pushed the forecast up."), facts) != []


def test_an_input_column_ending_in_a_code_is_not_a_raw_name():
    facts = xai_facts("minimalist") | {"main_drivers": [{"name": "rainfall lag1", "direction": "up"}], "unreliable_features": []}
    assert check_raw_names(summary("Rainfall lag1 pushed the forecast up."), facts) == []
    assert check_raw_names(summary("Rainfall lag 2 pushed the forecast up."), facts) != []


# tenth review: two gaps that let a wrong reply through
def test_every_direction_reversed_in_the_down_by_and_up_by_shape_is_caught():
    facts = xai_facts("multistep", "decision_maker")
    text = ("The model's forecast for Bokeo was pushed down by cases in 2009-04 to 2010-12 "
            "and pushed up by rainfall and temperature.")
    assert check_directions(summary(text), facts) == ["summary: a main driver is given the opposite direction to the facts."]


def test_the_good_down_by_and_up_by_shape_passes():
    facts = xai_facts("multistep", "decision_maker")
    text = ("The model's forecast for Bokeo was pushed up by cases in 2009-04 to 2010-12 "
            "and pushed down by rainfall and temperature.")
    assert check_directions(summary(text), facts) == []


@pytest.mark.parametrize("example", ["no_driver", "not_judged"])
@pytest.mark.parametrize("text", [
    "Recent cases in Bokeo clearly pushed the forecast up, and every run agreed on this.",
    "The forecast was pushed down by rainfall.",
])
def test_a_direction_with_no_main_driver_is_caught(example, text):
    problems = check_drivers(summary(text), xai_facts(example, "decision_maker"))
    assert "summary: an input is given a direction, but the facts name no main driver." in problems


@pytest.mark.parametrize("example", ["no_driver", "not_judged"])
@pytest.mark.parametrize("text", [
    "No input clearly pushed the forecast up or down.",
    "The forecast of dengue cases for Bokeo went up.",
    "It is unclear whether cases pushed the forecast up.",
])
def test_no_main_driver_wording_passes(example, text):
    assert check_drivers(summary(text), xai_facts(example, "decision_maker")) == []


# Known weaknesses: correct replies the check still rejects (tenth review). Left to the eval
# run on real replies, which shows whether the local model writes like this; see the
# "Known false failures" in the step's docstring. The day one passes, strict xfail fails
# this test, and the row moves to the passing table.
KNOWN_FALSE_FAILURES = {
    "a_word_between_what_and_causes": (
        "causal", MULTI, "Rainfall pushed the forecast down; what actually causes outbreaks in Bokeo is a separate question."),
    "this_for_the_forecast": (
        "causal", MINI, "The forecast went down, and this was due to few outbreaks in past years."),
    "forecast_named_after_the_cause": (
        "causal", MINI, "Rainfall caused most of the rise, and the forecast went up."),
    "disease_word_pointing_back": (
        "causal", MINI, "Rainfall raised the forecast, but recent dengue cases caused most of the rise."),
    "this_for_the_change": (
        "causal", MINI, "The forecast for Bokeo dropped, and lower rainfall caused this."),
    "adjective_before_the_drop": (
        "causal", MINI, "Temperature lowered the forecast, and rainfall caused the remaining drop."),
    "estimate_for_the_forecast": (
        "causal", MINI, "Rainfall raised the forecast, and in turn led to a higher dengue estimate for Bokeo."),
    "uncertainty_around_a_driver": (
        "directions", MULTI, "The weak fit increases the uncertainty around rainfall and temperature."),
    "doubts_about_a_driver": (
        "directions", MULTI, "The weak fit raises doubts about how rainfall and temperature behave."),
    "a_good_fit_in_general": (
        "certainty", MULTI, "The surrogate fit was weak, with a median R² of 0.17; a good fit requires an R² much closer to 1."),
    "a_poor_fit_ruled_out": (
        "certainty", MINI, "The surrogate fit was good (median R² 0.95), which rules out a poor fit as the reason."),
    # PR #36 second review: wordings of the new checks, left to the eval run (docs/contributor/pr_review.md)
    "no_main_driver_changed_direction": (
        "drivers", MINI, "Temperature and rainfall pushed the forecast down. No main driver changed direction between runs."),
    "no_input_qualified_as_unreliable": (
        "drivers", MINI, "Temperature and rainfall pushed the forecast down. No input qualified as unreliable."),
    "says_nothing_about_the_level": (
        "directions", MINI, "The explanation says nothing about higher or lower rainfall."),
    "full_explanation_of_something_else": (
        "certainty", MINI, "The surrogate fit was good (median R² 0.95). The caveats below give a full explanation of the limits."),
    "partial_picture_of_the_data": (
        "certainty", MINI, "The surrogate fit was good (median R² 0.95). The cases data give only a partial picture of reporting."),
    # PR #36 third review
    "no_single_input_with_two_drivers": (
        "drivers", MINI, "Temperature and rainfall pushed the forecast down. No single input clearly drove this forecast."),
    "no_input_outside_these_two": (
        "drivers", MINI, "Temperature and rainfall pushed the forecast down. No input outside these two clearly drove it."),
    "more_rainfall_driven": (
        "directions", MINI, "The forecast was more rainfall-driven than temperature-driven."),
    "less_temperature_data": (
        "directions", MINI, "The model had less temperature data to go on."),
}


@pytest.mark.xfail(strict=True, reason="known false failure, left to the eval run")
@pytest.mark.parametrize("case", KNOWN_FALSE_FAILURES)
def test_known_false_failures(case):
    step, facts, text = KNOWN_FALSE_FAILURES[case]
    assert xai_check_steps(summary(text), facts, "epidemiologist")[step] == []


# ── the bigger eval, step 1 (2026-12-27): wrong sentences the writers wrote that passed ──
# The wrong rows are from the XAI runs of 2026-12-25 and 2026-12-27 (FINDINGS §25, §26).

# id: (facts, text)
COMPLETENESS_CORRECT = {
    "partial_with_a_weak_fit": (MULTI, "The fit is weak, so the explanation is only partial."),
    "not_partial_with_a_good_fit": (MINI, "The fit is good, so the explanation is not partial."),
    "partial_hypothetical": (MINI, "The fit is good; a weak fit would have meant the explanation is only partial."),
    "not_a_full_explanation": (MULTI, "This is not a full explanation of the model."),
    "not_full_beside_not_causal": (MINI, "The explanation is not full: it shows what the model relied on, not what causes outbreaks."),
    "drivers_reliable": (MINI, "The direction of both main drivers is reliable: it held up in every run."),
    # PR #36 review: "partially" or "partly" about the forecast, and a complete explanation elsewhere
    "partially_driven": (MINI, "The forecast went down, and it was partially driven by temperature."),
    "this_is_partially_because": (MINI, "This is partially because recent cases pushed the forecast up."),
    "input_only_partly_explains": (MINI, "Rainfall only partly explains the drop; temperature also pushed it down."),
    "complete_explanation_elsewhere": (MINI, "For a complete explanation of the method, see the caveats below."),
    # 2026-12-29 rerun: "it" or "this" with full or complete, about something else or negated
    "it_is_not_complete": (MINI, "The explanation covers one forecast, so it is not complete."),
    "direction_reliable_it_is": (MINI, "The direction of temperature held up in every run, so it is reliable."),
    "it_is_completely_driven": (MINI, "The forecast went down; it is completely driven by temperature and rainfall."),
    # PR #49 review
    "it_is_full_of_caveats": (MINI, "The explanation has limits, so read it with care: it is full of caveats."),
}
# id: (facts, text)
COMPLETENESS_WRONG = {
    "partial_with_a_good_fit": (MINI, "The explanation is only partial because the fit is weak."),
    "fit_only_partial": (MINI, "However, the fit is only partial due to unreliable inputs and unvalidated thresholds."),
    "partial_for_another_reason": (MINI, "The explanation is partial due to the presence of unreliable inputs."),
    "full": (MINI, "The explanation is full."),
    "full_with_a_good_fit": (MINI, "The fit is good, so the explanation is full."),
    "reliable": (MINI, "The explanation is reliable."),
    "complete_explanation": (MULTI, "This gives a complete explanation of the forecast."),
    "explanation_only_partly_captures": (MINI, "The explanation only partly captures what the model does."),
    # PR #36 second review: "partially" about the explanation itself
    "explanation_partially_reliable": (MINI, "The explanation is partially reliable."),
    # 14b, both runs: the prompt's "not what causes outbreaks" is not a negation of "full"
    "full_beside_not_causal": (MINI, "The explanation is full, and it shows what the model relied on, not what causes outbreaks."),
    # 14b, 2026-12-29 rerun (passed layer 1, the judge caught it): "it" is the explanation
    "so_it_is_complete": (MULTI, "The explanation is based on a good fit, so it is complete."),
    "this_is_full": (MINI, "The runs agreed and the fit is good, so this is therefore full."),
    # PR #49 review
    "its_complete": (MINI, "The fit is good, so it's complete."),
    "its_complete_curly": (MINI, "The fit is good, so it’s complete."),
}


@pytest.mark.parametrize("case", COMPLETENESS_CORRECT)
def test_completeness_said_rightly_passes(case):
    facts, text = COMPLETENESS_CORRECT[case]
    assert [p for p in check_certainty(summary(text), facts, "decision_maker") if "R²" not in p] == []


@pytest.mark.parametrize("case", COMPLETENESS_WRONG)
def test_completeness_said_wrongly_is_caught(case):
    facts, text = COMPLETENESS_WRONG[case]
    assert check_certainty(summary(text), facts, "decision_maker") != []


NAMED = "Temperature and rainfall pushed the forecast down. "
# id: text after the drivers are named (MINI_DHO: temperature and rainfall, both down)
NO_DRIVER_CLAIM_CORRECT = {
    "no_other_input": "No other input clearly drove this forecast.",
    "apart_from_these": "Apart from these, no input clearly drove the forecast.",
    "besides_the_drivers": "No input besides temperature and rainfall clearly drove it.",
    "cannot_say_sizes": "The explanation cannot say how large each effect was.",
    "hypothetical": "If no input had qualified, no main driver would be named.",
    # 7b, 2026-12-27: true when declared_by_model is null
    "which_inputs_the_model_uses": "However, the explanation cannot say which inputs the model uses.",
    # PR #36 review: about one direction, and about several drivers together
    "none_pushed_it_up": "No main driver pushed the forecast up.",
    "no_single_input_alone": "No single input drove the forecast on its own.",
}
NO_DRIVER_CLAIM_WRONG = {
    "no_input_clearly_drove": "No input clearly drove this forecast, as judged by the runs.",
    "cannot_say_which_inputs": "The explanation cannot say which inputs mattered most.",
    "no_main_driver": "There is no main driver for this forecast.",
    "could_not_show_any": "The explanation could not show that any input clearly drove this forecast.",
    "neither_direction": "No input clearly drove the forecast up or down.",
    # PR #36 second review: the direction the drivers have, and runs combined
    "the_drivers_direction": "No input clearly drove this forecast down.",
    "runs_combined": "No input clearly drove this forecast, judged across all runs combined.",
}


@pytest.mark.parametrize("case", NO_DRIVER_CLAIM_CORRECT)
def test_room_for_the_drivers_passes(case):
    assert check_drivers(summary(NAMED + NO_DRIVER_CLAIM_CORRECT[case]), MINI_DHO) == []


@pytest.mark.parametrize("case", NO_DRIVER_CLAIM_WRONG)
def test_no_driver_wording_with_drivers_is_caught(case):
    problems = check_drivers(summary(NAMED + NO_DRIVER_CLAIM_WRONG[case]), MINI_DHO)
    assert problems == ["The reply says no input clearly drove the forecast, but the facts name main drivers."]


@pytest.mark.parametrize("example", ["no_driver", "not_judged"])
def test_no_driver_wording_passes_when_there_is_none(example):
    text = "No input clearly drove this forecast; the explanation cannot say which inputs mattered most."
    assert check_drivers(summary(text), xai_facts(example, "decision_maker")) == []


INPUT_LEVEL_CORRECT = {
    "not_about_the_level": "This does not mean that more rain gives fewer cases.",
    "whether_higher": "It does not say whether rainfall was higher or lower than usual.",
    "lowered_the_forecast": "Rainfall and temperature lowered the forecast.",
    "fewer_cases": "Rainfall pushed the forecast toward fewer cases.",
    "more_weight": "The model gave more weight to temperature than to rainfall.",
    # PR #36 review: a verb before an input, and the general rule denied
    "verb_before_possessive": "The weak fit reduced rainfall's reliability.",
    "general_rule_denied": "Higher rainfall is not what causes outbreaks.",
}
INPUT_LEVEL_WRONG = {
    "higher_rainfall": "The model leaned on higher rainfall and higher temperatures for this forecast.",
    "lower_temperature": "Lower temperature pushed the forecast down.",
    "more_rain": "More rain pushed the forecast down.",
}


@pytest.mark.parametrize("case", INPUT_LEVEL_CORRECT)
def test_an_input_without_a_level_passes(case):
    assert check_directions(summary(INPUT_LEVEL_CORRECT[case]), MINI_DHO) == []


@pytest.mark.parametrize("case", INPUT_LEVEL_WRONG)
def test_an_input_said_to_be_high_or_low_is_caught(case):
    problems = check_directions(summary(INPUT_LEVEL_WRONG[case]), MINI_DHO)
    assert any("said to be high or low" in p for p in problems), problems
