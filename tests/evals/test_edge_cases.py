"""Tests for the made-up edge cases (evals/edge_cases.py)."""

import pytest

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.facts import build_evaluation_facts
from evals.edge_cases import make_edge_cases
from evals.inputs import EVALUATION_FILES as INPUTS

# What each case must show in the epidemiologist's facts (the audience with every fact).
EXPECTED = {
    "no_outbreaks_unrated_accuracy": {
        "statuses": {("outbreak_detection", "sensitivity_status"): "unknown",
                     ("accuracy", "error_level"): "unknown"},
        "caveats": {"no_outbreaks", "accuracy_unclassified"},
    },
    "few_without_outbreak_worse_ahead": {
        "statuses": {("outbreak_detection", "specificity_status"): "too_few_non_outbreaks",
                     ("horizons", "trend"): "degrades_with_horizon"},
        "caveats": {"few_non_outbreaks"},
    },
    "strong_but_few_outbreaks": {
        "statuses": {("outbreak_detection", "sensitivity_status"): "too_few_outbreaks",
                     ("outbreak_detection", "specificity_status"): "high",
                     ("accuracy", "error_level"): "low_error",
                     ("calibration", "bias"): "unbiased",
                     ("interval_coverage", "coverage_10_90_class"): "well_calibrated",
                     ("interval_coverage", "coverage_25_75_class"): "well_calibrated"},
        "caveats": {"few_outbreaks"},
    },
}


@pytest.fixture(scope="module")
def base():
    return load_evaluation(INPUTS["lao_large"])


def test_the_cases_are_the_expected_ones(base):
    assert set(make_edge_cases(base)) == set(EXPECTED)


@pytest.mark.parametrize("name", EXPECTED)
def test_each_case_shows_its_edge(base, name):
    _, result = make_edge_cases(base)[name]
    facts = build_evaluation_facts(result, "epidemiologist")
    for (part, key), status in EXPECTED[name]["statuses"].items():
        assert facts[part][key] == status, (part, key)
    assert EXPECTED[name]["caveats"] <= set(facts["caveats"])


@pytest.mark.parametrize("name", EXPECTED)
def test_each_case_stays_consistent(base, name):
    """The counts add up to the places and periods checked, and the rates follow the counts."""
    _, result = make_edge_cases(base)[name]
    o = result.outbreak_metrics
    c = o.counts
    assert c.tp + c.fp + c.fn + c.tn == o.n_evaluated
    assert o.sensitivity == (c.tp / (c.tp + c.fn) if c.tp + c.fn else None)
    assert o.specificity == (c.tn / (c.tn + c.fp) if c.tn + c.fp else None)


def test_the_strong_case_tables_agree_with_its_summary(base):
    _, result = make_edge_cases(base)["strong_but_few_outbreaks"]
    facts = build_evaluation_facts(result, "epidemiologist")
    assert {row["bias"] for row in facts["horizons"]["by_horizon"]} == {"unbiased"}
    assert {row["bias"] for row in facts["locations"]} == {"unbiased"}
    assert {row["coverage_10_90_class"] for row in facts["locations"]} == {"well_calibrated"}


def test_each_case_has_a_description(base):
    for name, (description, _) in make_edge_cases(base).items():
        assert description and description[0].islower() and not description.endswith("."), name


def test_the_base_result_is_not_changed(base):
    before = base.model_dump()
    make_edge_cases(base)
    assert base.model_dump() == before


def test_the_horizon_case_keeps_mae_in_step_with_crps(base):
    """Only the CRPS trend is made up: MAE moves with it, so the table stays believable."""
    _, result = make_edge_cases(base)["few_without_outbreak_worse_ahead"]
    before = {h.horizon_distance: h.metrics for h in base.per_horizon}
    for h in result.per_horizon:
        old = before[h.horizon_distance]
        assert h.metrics.mae / h.metrics.crps == pytest.approx(old.mae / old.crps)
