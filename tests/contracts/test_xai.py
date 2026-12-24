"""The XAI contract: one forecast's LIME results, one run per seed."""

import pytest
from pydantic import ValidationError

from chap_llm.contracts.xai import FeatureWeight, SegmentSpan
from tests.factories_xai import MULTISTEP_SEGMENTS, SETTINGS, make_lime_result, make_run, spans


@pytest.mark.parametrize("example,top", [
    ("minimalist", ["mean_temperature", "rainfall"]),
    ("multistep", ["disease_cases_lag_0", "rainfall"]),
])
def test_the_real_runs_fit_the_contract(example, top):
    result = make_lime_result(example)
    assert [run.seed for run in result.runs] == [0, 1, 2, 3, 4]
    assert [w.feature for w in result.runs[0].weights[:2]] == top
    assert [span.lag for span in result.segment_periods["disease_cases"]] == list(range(10))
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
    rows = [(lag, "2024-01", "2024-06") for lag in lags]
    with pytest.raises(ValidationError, match="one span per lag"):
        make_lime_result(segment_periods={"disease_cases": spans(rows)})


@pytest.mark.parametrize("inputs", [[], ["disease_cases", "rainfall"]])
def test_segment_periods_must_cover_exactly_the_inputs_with_lags(inputs):
    with pytest.raises(ValidationError, match="spans for the inputs with lags"):
        make_lime_result("multistep", segment_periods={name: spans(MULTISTEP_SEGMENTS) for name in inputs})


def test_each_input_may_have_its_own_segments():
    """Data-driven segmenters cut each input's history differently."""
    runs = [make_run(seed, weights=(("disease_cases_lag_0", 0.5), ("disease_cases_lag_1", 0.1),
                                    ("rainfall_lag_0", -0.4), ("rainfall_lag_1", 0.05))) for seed in (0, 1)]
    periods = {
        "disease_cases": spans([(0, "2009-01", "2010-12"), (1, "1998-01", "2008-12")]),
        "rainfall": spans([(0, "2010-06", "2010-12"), (1, "1998-01", "2010-05")]),
    }
    result = make_lime_result(runs=runs, segment_periods=periods)
    assert result.segment_periods["rainfall"][0].first_period == "2010-06"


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


def test_segments_out_of_lag_order_are_rejected():
    rows = list(MULTISTEP_SEGMENTS)
    rows[0], rows[9] = (0, *rows[9][1:]), (9, *rows[0][1:])   # lag 0 gets the oldest span
    with pytest.raises(ValidationError, match="lag 0 is the most recent"):
        make_lime_result("multistep", segment_periods={"disease_cases": spans(rows)})


@pytest.mark.parametrize("row", [(1, "2008W01", "2008W52"), (1, "2008-1", "2009-03")])
def test_segments_with_mixed_period_formats_are_rejected(row):
    """Weekly "2008W01" and monthly "2008-01" have the same length but not the same format."""
    rows = list(MULTISTEP_SEGMENTS)
    rows[1] = row
    with pytest.raises(ValidationError, match="mix"):
        make_lime_result("multistep", segment_periods={"disease_cases": spans(rows)})


@pytest.mark.parametrize("kw", [dict(r2=1.2), dict(n_eff=0.0)])
def test_an_impossible_fit_or_effective_n_is_rejected(kw):
    with pytest.raises(ValidationError):
        make_run(**kw)


def test_a_negative_r2_is_allowed():
    assert make_run(r2=-0.3).surrogate_r2 == -0.3


def test_a_future_feature_beyond_the_horizon_is_rejected():
    runs = [make_run(seed, weights=(("rainfall_fut_1", -0.4), ("rainfall_fut_3", 0.1))) for seed in (0, 1)]
    with pytest.raises(ValidationError, match="beyond horizon 2"):
        make_lime_result(runs=runs, horizon=2)


def test_the_same_feature_name_must_have_the_same_parts_in_every_seed():
    as_lag = make_run(1, weights=(("cases_lag_12", 0.3), ("rainfall", -0.4)))   # input "cases", lag 12
    column = FeatureWeight(feature="cases_lag_12", input="cases_lag_12", coefficient=0.3)
    as_column = as_lag.model_copy(update={"seed": 0, "weights": [as_lag.weights[0], column]})
    assert {w.feature for w in as_column.weights} == {w.feature for w in as_lag.weights}
    with pytest.raises(ValidationError, match="same parts"):
        make_lime_result(runs=[as_column, as_lag])


@pytest.mark.parametrize("declared,match", [([], "at least 1"), (["rainfall", "rainfall"], "repeats an input")])
def test_declared_inputs_must_be_none_or_a_list_without_repeats(declared, match):
    with pytest.raises(ValidationError, match=match):
        make_lime_result(features_used_by_model=declared)


@pytest.mark.parametrize("field", ["granularity", "num_perturbations"])
def test_settings_below_one_are_rejected(field):
    with pytest.raises(ValidationError):
        SETTINGS.model_validate(SETTINGS.model_dump() | {field: 0})


def test_an_effective_n_above_the_perturbations_is_rejected():
    with pytest.raises(ValidationError, match="Effective N above the 300"):
        make_lime_result(runs=[make_run(n_eff=301.0)])


def test_segment_spans_are_stored_in_lag_order():
    """chap-core's segmenter lists the oldest segment first; list position must equal lag."""
    result = make_lime_result("multistep", segment_periods={"disease_cases": spans(reversed(MULTISTEP_SEGMENTS))})
    assert [span.lag for span in result.segment_periods["disease_cases"]] == list(range(10))
    assert result.segment_periods["disease_cases"][0].first_period == "2009-04"


def test_a_future_step_feature_at_horizon_one_is_rejected():
    runs = [make_run(seed, weights=(("rainfall_fut_1", -0.4), ("population", 0.1))) for seed in (0, 1)]
    with pytest.raises(ValidationError, match="horizon above 1"):
        make_lime_result(runs=runs, horizon=1)


def test_an_input_both_whole_and_split_into_future_steps_is_rejected():
    runs = [make_run(seed, weights=(("rainfall", -0.4), ("rainfall_fut_1", 0.1))) for seed in (0, 1)]
    with pytest.raises(ValidationError, match="not both: \\['rainfall'\\]"):
        make_lime_result(runs=runs, horizon=2)


def test_a_run_changed_after_it_was_built_is_checked_again():
    run = make_run()
    unsorted = run.model_copy(update={"weights": list(reversed(run.weights))})
    result = make_lime_result(runs=[unsorted])
    assert [w.feature for w in result.runs[0].weights] == ["rainfall", "population"]
    repeated = run.model_copy(update={"weights": [run.weights[0], run.weights[0]]})
    with pytest.raises(ValidationError, match="repeated"):
        make_lime_result(runs=[repeated])


@pytest.mark.parametrize("field", ["model_name", "location", "model_version", "training_data"])
def test_empty_text_is_rejected(field):
    with pytest.raises(ValidationError):
        make_lime_result(**{field: ""})


def test_an_empty_feature_name_is_rejected():
    with pytest.raises(ValidationError):
        FeatureWeight(feature="", input="", coefficient=0.1)


@pytest.mark.parametrize("target,match", [(" ", "target is blank"), ("cases", "not an input of the explanation")])
def test_a_target_must_name_an_input_of_the_explanation(target, match):
    with pytest.raises(ValueError, match=match):
        make_lime_result(target=target)
