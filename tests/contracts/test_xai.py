"""The XAI contract: one forecast's LIME results, one run per seed."""

import pytest
from pydantic import ValidationError

from chap_llm.contracts.xai import FeatureWeight, SegmentSpan
from tests.factories_xai import MULTISTEP_SEGMENTS, make_lime_result, make_run


@pytest.mark.parametrize("example,top", [
    ("minimalist", ["mean_temperature", "rainfall"]),
    ("multistep", ["disease_cases_lag_0", "rainfall"]),
])
def test_the_real_runs_fit_the_contract(example, top):
    result = make_lime_result(example)
    assert [run.seed for run in result.runs] == [0, 1, 2, 3, 4]
    assert [w.feature for w in result.runs[0].weights[:2]] == top
    assert [span.lag for span in result.segment_periods] == list(range(10))
    assert result.features_used_by_model is None


def test_optional_fields_may_be_missing():
    result = make_lime_result(runs=[make_run()], model_version=None, training_data=None)
    assert result.runs[0].delta_eloss is None and result.training_data is None


def test_two_runs_with_the_same_seed_are_rejected():
    with pytest.raises(ValidationError, match="its own seed"):
        make_lime_result(runs=[make_run(seed=1), make_run(seed=1)])


def test_runs_with_different_features_are_rejected():
    other = make_run(seed=2, weights=(("rainfall", -2.0), ("mean_temperature", 0.1)))
    with pytest.raises(ValidationError, match="same features"):
        make_lime_result(runs=[make_run(seed=1), other])


@pytest.mark.parametrize("lags", [(0, 0, 2), (0,), tuple(range(11))])
def test_segment_periods_must_have_one_span_per_lag_in_the_weights(lags):
    spans = [SegmentSpan(lag=lag, first_period="2024-01", last_period="2024-06") for lag in lags]
    with pytest.raises(ValidationError, match="one span per lag"):
        make_lime_result(segment_periods=spans)


def test_a_segment_that_runs_backwards_is_rejected():
    with pytest.raises(ValidationError, match="runs backwards"):
        SegmentSpan(lag=0, first_period="2012-12", last_period="2001-01")


def test_a_feature_repeated_in_one_run_is_rejected():
    with pytest.raises(ValidationError, match="repeated: \\['rainfall'\\]"):
        make_run(weights=(("rainfall", -2.0), ("rainfall", 1.0), ("population", 0.1)))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_coefficient_or_fit_that_is_not_a_finite_number_is_rejected(bad):
    with pytest.raises(ValidationError):
        make_run(weights=(("rainfall", bad), ("population", 0.1)))
    with pytest.raises(ValidationError):
        make_run(r2=bad)


def test_weights_are_sorted_by_size_largest_first():
    run = make_run(weights=(("population", 0.1), ("mean_temperature", 0.5), ("rainfall", -2.0)))
    assert [w.feature for w in run.weights] == ["rainfall", "mean_temperature", "population"]


@pytest.mark.parametrize("parts", [
    dict(feature="disease_cases_lag_3", input="disease_cases", lag=3),
    dict(feature="rainfall_fut_2", input="rainfall", future_step=2),
    dict(feature="rainfall", input="rainfall"),
    dict(feature="cases_lag_12", input="cases_lag_12"),   # a column whose own name ends in _lag_<n>
])
def test_a_feature_name_matching_its_parts_is_accepted(parts):
    assert FeatureWeight(coefficient=0.1, **parts).feature == parts["feature"]


@pytest.mark.parametrize("parts", [
    dict(feature="rainfall_fut_1", input="rainfall"),
    dict(feature="disease_cases_lag_3", input="disease_cases", lag=2),
    dict(feature="rainfall_lag_0", input="rainfall", lag=0, future_step=1),
])
def test_a_feature_name_that_does_not_match_its_parts_is_rejected(parts):
    with pytest.raises(ValidationError):
        FeatureWeight(coefficient=0.1, **parts)


def test_a_declared_input_with_no_weight_is_kept_for_the_facts_layer():
    result = make_lime_result(features_used_by_model=["disease_cases", "rainfall", "population_density"])
    assert "population_density" in result.features_used_by_model


def _spans(rows):
    return [SegmentSpan(lag=lag, first_period=f, last_period=l) for lag, f, l in rows]


def test_segments_out_of_lag_order_are_rejected():
    rows = list(MULTISTEP_SEGMENTS)
    rows[0], rows[9] = (0, *rows[9][1:]), (9, *rows[0][1:])   # lag 0 gets the oldest span
    with pytest.raises(ValidationError, match="lag 0 is the most recent"):
        make_lime_result("multistep", segment_periods=_spans(rows))


def test_segments_with_mixed_period_formats_are_rejected():
    rows = list(MULTISTEP_SEGMENTS)
    rows[1] = (1, "2008-1", "2009-03")
    with pytest.raises(ValidationError, match="mix period formats"):
        make_lime_result("multistep", segment_periods=_spans(rows))


@pytest.mark.parametrize("kw", [dict(r2=1.2), dict(n_eff=0.0)])
def test_an_impossible_fit_or_effective_n_is_rejected(kw):
    with pytest.raises(ValidationError):
        make_run(**kw)


def test_a_negative_r2_is_allowed():
    assert make_run(r2=-0.3).surrogate_r2 == -0.3
