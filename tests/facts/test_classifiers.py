"""Pure classification functions of the facts layer.

Classifiers compare the ROUNDED value (the number placed in the facts), and values
exactly on a band edge stay inside the band. Those cases are marked below.
"""

import json

import pytest

from chap_llm.facts.evaluation import (
    classify_bias,
    classify_coverage,
    classify_error,
    classify_horizon_trend,
    classify_sensitivity,
    classify_specificity,
)
from chap_llm.facts import build_evaluation_facts
from tests.factories import make_result


@pytest.mark.parametrize("x,expected", [
    (None, "unknown"),
    (0.1, "low_error"), (0.4, "moderate_error"), (0.8, "high_error"),
    (0.2994, "low_error"),
    (0.2996, "moderate_error"),   # shown as 0.3, which is not below 0.3
])
def test_classify_error(x, expected):
    assert classify_error(x) == expected


@pytest.mark.parametrize("x,expected", [
    (0.5, "unbiased"), (0.59, "unbiased"),
    (0.6, "unbiased"), (0.4, "unbiased"),            # band edges
    (0.60004, "unbiased"),                            # shown as 0.6
    (0.61, "overestimates"), (0.8, "overestimates"),
    (0.39, "underestimates"), (0.2, "underestimates"),
])
def test_classify_bias(x, expected):
    assert classify_bias(x) == expected


@pytest.mark.parametrize("obs,nom,expected", [
    (0.8, 0.8, "well_calibrated"), (0.9, 0.8, "well_calibrated"),
    (0.7, 0.8, "well_calibrated"),    # edge: 0.8 - 0.1 is 0.7000000000000001 in floats
    (0.4, 0.5, "well_calibrated"), (0.6, 0.5, "well_calibrated"),
    (0.69996, 0.8, "well_calibrated"),                # shown as 0.7
    (0.69, 0.8, "intervals_too_narrow"), (0.5, 0.8, "intervals_too_narrow"),
    (0.91, 0.8, "intervals_too_wide"), (0.95, 0.8, "intervals_too_wide"),
])
def test_classify_coverage(obs, nom, expected):
    assert classify_coverage(obs, nom) == expected


@pytest.mark.parametrize("classify", [classify_sensitivity, classify_specificity])
def test_rate_none_is_unknown_not_low(classify):
    assert classify(None, 0) == "unknown"


def test_rate_too_few_events_takes_precedence_over_band():
    assert classify_sensitivity(1.0, 2) == "too_few_outbreaks"
    assert classify_specificity(1.0, 2) == "too_few_non_outbreaks"


@pytest.mark.parametrize("rate,expected", [
    (0.9, "high"), (0.85, "high"),
    (0.7996, "high"),                                 # shown as 0.8
    (0.6, "moderate"), (0.2, "low"),
])
def test_sensitivity_bands(rate, expected):
    assert classify_sensitivity(rate, 20) == expected


@pytest.mark.parametrize("rate,expected", [
    (0.95, "high"),
    (0.8996, "high"),                                 # shown as 0.9
    # specificity is stricter than sensitivity: 0.85 is "high" for sensitivity only
    (0.85, "moderate"), (0.8, "moderate"),
    (0.69, "low"), (0.6, "low"),
])
def test_specificity_bands(rate, expected):
    assert classify_specificity(rate, 20) == expected


@pytest.mark.parametrize("horizons,expected", [
    (((1, 5.0), (3, 10.0)), "degrades_with_horizon"),
    (((1, 10.0), (3, 10.5)), "stable"),
    (((1, 1.0004), (3, 1.2496)), "degrades_with_horizon"),   # shown as 1.0 and 1.25
    (((1, 10.0),), "unknown"),                                 # one horizon: nothing to compare
    (((1, 0.0), (3, 5.0)), "unknown"),                         # zero baseline: no ratio
])
def test_horizon_trend(horizons, expected):
    assert classify_horizon_trend(make_result(horizons=horizons).per_horizon) == expected


# ── NaN is missing data, never a healthy value ────────────────────────────────

NAN = float("nan")


@pytest.mark.parametrize("call", [
    lambda: classify_error(NAN),
    lambda: classify_bias(NAN),
    lambda: classify_bias(None),
    lambda: classify_coverage(NAN, 0.8),
    lambda: classify_coverage(None, 0.8),
    lambda: classify_sensitivity(NAN, 10),
    lambda: classify_specificity(NAN, 10),
])
def test_missing_value_is_unknown(call):
    assert call() == "unknown"


def test_nan_in_slices_gives_unknown_and_valid_json():
    r = make_result()
    r.per_location[0].metrics.ratio_above_truth = NAN
    r.per_location[0].metrics.coverage_10_90 = NAN
    r.per_location[0].metrics.crps = NAN
    r.per_horizon[-1].metrics.crps = NAN
    facts = build_evaluation_facts(r, "epidemiologist")
    loc = next(x for x in facts["locations"] if x["location"] == r.per_location[0].location)
    assert loc["bias"] == "unknown"
    assert loc["coverage_10_90_class"] == "unknown"
    assert loc["crps"] is None
    assert facts["horizons"]["trend"] == "unknown"
    json.dumps(facts, allow_nan=False)  # NaN must not leak into the LLM prompt
