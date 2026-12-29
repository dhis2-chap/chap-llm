"""The caveat sentences of a signal, and the sentence on the threshold rule for the decision maker."""

import re

import pytest

from chap_llm.contracts.audience import AUDIENCES
from chap_llm.contracts.signal import CSumRule, PercentileRule, SeasonalRule
from chap_llm.facts.signal import build_signal_facts
from chap_llm.facts.signal.caveats import CAVEAT_TEXTS, THRESHOLD_RULE_CODE, caveat_sentences
from tests.factories_signal import CASES, make_level, make_signal

DM = "decision_maker"


def sentences(result, audience=DM):
    facts = build_signal_facts(result, audience)
    return caveat_sentences(facts["caveats"] + facts["caveats_code_only"], audience, facts)


def test_the_codes_with_a_sentence_are_the_codes_the_facts_layer_can_emit():
    results = [*CASES.values(), make_signal(make_level("monitor"), make_level("action", None))]
    emitted = set()
    for result in results:
        facts = build_signal_facts(result, "epidemiologist")
        emitted |= {*facts["caveats"], *facts["caveats_code_only"]}
    assert set(CAVEAT_TEXTS) == emitted


@pytest.mark.parametrize("level,text", [
    (
        make_level(),
        "An outbreak was defined as more cases than a threshold set from the cases reported at the same "
        "time of year, using 5 years of past data.",
    ),
    (
        make_level(used=1),
        "An outbreak was defined as more cases than a threshold set from the cases reported at the same "
        "time of year, using 1 of the 5 requested years of past data, so the outbreak threshold may be less reliable.",
    ),
    (
        make_level(rule=PercentileRule(quantile=0.75), used=1),    # no number of years requested
        "An outbreak was defined as more cases than a threshold set from the cases reported at the same "
        "time of year, using only 1 year of past data, so the outbreak threshold may be less reliable.",
    ),
    (
        make_level(rule=SeasonalRule(std_multiplier=2), used=3),
        "An outbreak was defined as more cases than a threshold set from the average number of cases at the same "
        "time of year, using only 3 years of past data, so the outbreak threshold may be less reliable.",
    ),
    (
        make_level(rule=CSumRule(std_multiplier=2), used=8),
        "An outbreak was defined as more cases than a threshold set from the average number of cases around the "
        "same time of year, using 8 years of past data.",
    ),
])
def test_the_decision_maker_first_gets_the_threshold_rule(level, text):
    assert sentences(make_signal(level))[0] == (THRESHOLD_RULE_CODE, text)


def test_c_sum_in_january_is_not_told_as_missing_data():
    level = make_level(rule=CSumRule(std_multiplier=2, baseline_years_requested=5), used=4)
    assert sentences(make_signal(level, period="2010-01", last_data_period=None))[0][1] == (
        "An outbreak was defined as more cases than a threshold set from the average number of cases around the "
        "same time of year, using 4 years of past data.")


@pytest.mark.parametrize("monitor,action,level", [
    (0.8, 0.3, "monitor"),    # a signal at the lower level
    (0.3, 0.1, "monitor"),    # no signal: the level closest to being reached
    (None, 0.1, "action"),
])
def test_with_several_levels_the_threshold_rule_names_the_one_it_is_about(monitor, action, level):
    text = sentences(make_signal(make_level("monitor", monitor), make_level("action", action)))[0][1]
    assert text.startswith(f'For the level "{level}" of the signal policy, an outbreak was defined as more cases')


@pytest.mark.parametrize("levels", [
    [make_level(chance=None)],
    [make_level("monitor", None), make_level("action", None, rule=SeasonalRule(std_multiplier=2))],
])
def test_when_nothing_was_judged_the_sentence_names_no_level_and_no_strategy(levels):
    """The same sentence is used for one level and for several, so it must fit both."""
    assert sentences(make_signal(*levels))[0] == (
        THRESHOLD_RULE_CODE,
        "Under the signal policy, an outbreak means more cases than a threshold set from past cases, "
        "but no threshold could be worked out for this place and period.",
    )


def test_the_threshold_rule_replaces_short_baseline_for_the_decision_maker_only():
    short = CASES["short history"]
    assert "short_baseline" not in dict(sentences(short))
    for audience in set(AUDIENCES) - {DM}:
        codes = dict(sentences(short, audience))
        assert "short_baseline" in codes and THRESHOLD_RULE_CODE not in codes


def test_short_baseline_stays_without_a_threshold_rule_in_the_facts():
    assert caveat_sentences(["short_baseline"], DM, {}) == [("short_baseline", CAVEAT_TEXTS["short_baseline"][DM])]


@pytest.mark.parametrize("audience,says_close", [("epidemiologist", True), ("district_health_officer", False), (DM, False)])
def test_with_few_samples_no_sentence_contradicts_the_percentages(audience, says_close):
    """80% with 50% needed is "just" with 10 samples. Only who is told about the samples may read "close"."""
    text = dict(sentences(make_signal(make_level(chance=0.8), n_samples=10), audience))["near_limit"]
    assert ("close" in text) == ("samples" in text) == says_close


@pytest.mark.parametrize("name", CASES)
def test_the_threshold_rule_uses_the_teams_words(name):
    """The shared terms test reads CAVEAT_TEXTS only, so it does not see this sentence."""
    text = sentences(CASES[name])[0][1]
    assert text.endswith(".")
    assert not re.search(r"_|\balerts?\b|\bthe system\b|\bbaseline\b", text, re.IGNORECASE)
