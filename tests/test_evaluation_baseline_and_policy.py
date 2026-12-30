"""The baseline comparison and the chosen signal policy in evaluation explanations.

The Modeling App's decision support setup shows "Does it beat a simple baseline?" and the signal policy the user
chose next to the explanation, so the facts carry both and the check makes the text agree with them.
"""

import json
from pathlib import Path

import pytest
from chap_core.assessment.thresholds.params import PercentileParams, SeasonalParams
from chap_core.database.signal_tables import SignalLevel

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.check import check_reply
from chap_llm.contracts.audience import SECTION_HEADINGS
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.evaluation.facts import classify_baseline_comparison

DATA = Path(__file__).parent / "data"
NAIVE, MULTISTEP, SEASONAL = DATA / "lao_naive_eval.nc", DATA / "lao_simple_multistep_eval.nc", DATA / "lao_seasonal_median_eval.nc"


@pytest.fixture(scope="module")
def naive_against_baseline():
    return load_evaluation(NAIVE, baseline=SEASONAL)


# ── adapter ──────────────────────────────────────────────────────────────────

def test_the_comparison_is_chap_cores_skill_ratio_on_crps(naive_against_baseline):
    """The value the app's baseline check shows: 1 - CRPS / baseline CRPS (both on the same Lao backtest)."""
    c = naive_against_baseline.baseline_comparison
    assert (c.baseline_model, c.metric) == ("builtin:seasonal_median", "crps")
    baseline_crps = load_evaluation(SEASONAL).global_metrics.crps
    assert c.skill_ratio == pytest.approx(1 - naive_against_baseline.global_metrics.crps / baseline_crps, abs=1e-6)
    assert c.skill_ratio < 0  # the naive model is worse than the seasonal median
    assert load_evaluation(MULTISTEP, baseline=SEASONAL).baseline_comparison.skill_ratio > 0


def test_without_a_baseline_there_is_no_comparison():
    assert load_evaluation(DATA / "eval.nc").baseline_comparison is None


def test_a_chosen_percentile_policy_is_used_and_marked_as_chosen():
    level = SignalLevel(name="signal", output_code="1", alarm_threshold=0.7,
                        threshold_params=PercentileParams(type="percentile", quantile=0.9, baseline_years=3))
    policy = load_evaluation(DATA / "eval.nc", signal_level=level).outbreak_metrics.alert_policy
    assert (policy.quantile, policy.baseline_years_requested, policy.exceedance_threshold, policy.source) == (0.9, 3, 0.7, "chosen")
    assert load_evaluation(DATA / "eval.nc").outbreak_metrics.alert_policy.source == "local_default"


def test_a_policy_that_is_not_percentile_is_refused_clearly():
    level = SignalLevel(name="signal", output_code="1", alarm_threshold=0.5,
                        threshold_params=SeasonalParams(type="seasonal", std_multiplier=2.0, baseline_years=5))
    with pytest.raises(NotImplementedError, match="percentile"):
        load_evaluation(DATA / "eval.nc", signal_level=level)


# ── facts ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("skill,status", [
    (0.12, "better_than_baseline"), (0.0, "same_as_baseline"), (-0.11, "worse_than_baseline"), (None, "unknown"),
])
def test_the_status_follows_the_apps_baseline_check(skill, status):
    assert classify_baseline_comparison(skill) == status


def test_each_reader_gets_the_comparison_at_their_level_of_detail(naive_against_baseline):
    facts = {a: build_evaluation_facts(naive_against_baseline, a)["baseline_comparison"] for a in SECTION_HEADINGS["evaluation"]}
    assert facts["epidemiologist"] == {"baseline_model": "builtin:seasonal_median", "metric": "CRPS",
                                       "status": "worse_than_baseline", "difference_percent": 11.0, "skill_ratio": -0.11}
    assert facts["district_health_officer"] == {"baseline_model": "builtin:seasonal_median", "status": "worse_than_baseline", "difference_percent": 11.0}
    assert facts["decision_maker"] == {"baseline_model": "builtin:seasonal_median", "status": "worse_than_baseline"}


def test_no_baseline_means_no_key_so_the_text_has_nothing_to_say(laos_evaluation):
    assert "baseline_comparison" not in build_evaluation_facts(laos_evaluation, "epidemiologist")


# ── check ────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def worse_facts(naive_against_baseline):
    return build_evaluation_facts(naive_against_baseline, "epidemiologist")


def baseline_problems(facts, body):
    reply = json.dumps({"summary": "Fine.", "sections": [{"heading": h, "body": body if i == 0 else "Fine."}
                        for i, h in enumerate(SECTION_HEADINGS["evaluation"]["epidemiologist"])]})
    return [p for p in check_reply(reply, "epidemiologist", facts).problems if "baseline" in p]


@pytest.mark.parametrize("body", [
    "The error is low for the range of cases, but the model is 11% worse than the seasonal median.",
    "It does not beat the simple baseline.",
    "The seasonal median does better than this model.",
    "The model fails to outperform the baseline model.",
    "The forecasts used 5 baseline years.",  # baseline years: not a comparison
])
def test_a_comparison_that_agrees_with_the_facts_passes(worse_facts, body):
    assert baseline_problems(worse_facts, body) == []


@pytest.mark.parametrize("body", [
    "The model is better than the seasonal median.",
    "It beats the baseline by 11%.",
    "The model outperforms the simple baseline model.",
    "The model is as good as the baseline.",
])
def test_a_comparison_that_contradicts_the_facts_fails(worse_facts, body):
    assert baseline_problems(worse_facts, body)


def test_comparing_with_a_baseline_without_one_in_the_facts_fails(laos_evaluation):
    facts = build_evaluation_facts(laos_evaluation, "epidemiologist")
    assert baseline_problems(facts, "The model is better than the baseline.")


def test_the_difference_percentage_counts_only_in_a_sentence_about_the_baseline(worse_facts):
    def number_problems(body):
        reply = json.dumps({"summary": "Fine.", "sections": [{"heading": h, "body": body if i == 0 else "Fine."}
                            for i, h in enumerate(SECTION_HEADINGS["evaluation"]["epidemiologist"])]})
        return [p for p in check_reply(reply, "epidemiologist", worse_facts).problems if "11" in p]
    assert number_problems("The model is 11% worse than the seasonal median.") == []
    assert number_problems("The model caught 11% of outbreaks.")
