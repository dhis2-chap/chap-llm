"""Pure classification functions of the facts layer.

Classifiers compare the ROUNDED value (the number placed in the facts), and values
exactly on a band edge stay inside the band. Those cases are marked below.
"""

import pytest

from chap_llm.facts.evaluation import (
    classify_bias,
    classify_coverage,
    classify_error,
    classify_horizon_trend,
    classify_sensitivity,
    classify_specificity,
)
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
