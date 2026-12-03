"""Tests for the evaluation adapter (uses the committed Laos example data; needs chap-core installed to read it)."""

import pytest


@pytest.mark.parametrize("metric", ["crps", "mae"])
def test_global_metric_matches_metrics_csv(laos_evaluation, laos_metrics_row, metric):
    assert getattr(laos_evaluation.global_metrics, metric) == pytest.approx(
        laos_metrics_row[metric], rel=1e-9
    )


@pytest.mark.parametrize("metric", ["crps", "mae"])
def test_per_location_metric_averages_to_global(laos_evaluation, metric):
    values = [getattr(r.metrics, metric) for r in laos_evaluation.per_location]
    assert sum(values) / len(values) == pytest.approx(
        getattr(laos_evaluation.global_metrics, metric), rel=1e-6
    )


def test_specificity_is_none_when_all_periods_are_outbreaks(laos_evaluation):
    """With the Laos subset (2 test periods, all 6 cells are outbreaks),
    there are no true-negatives or false-positives, so tn + fp == 0
    and specificity must be None — not 0 or any other value."""
    c = laos_evaluation.outbreak_metrics.counts
    assert (c.tn + c.fp) == 0, "precondition: no non-outbreak cells"
    assert laos_evaluation.outbreak_metrics.specificity is None


def test_baseline_years_used(laos_evaluation):
    """filter_to_baseline(baseline_years=5) on the Laos dataset returns only
    2010 and 2011 — data starts 2010 and last complete year before splits is 2011."""
    assert laos_evaluation.outbreak_metrics.alert_policy.baseline_years_used == 2
