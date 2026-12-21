"""The XAI contract: one forecast's LIME results, one run per seed."""

import pytest
from pydantic import ValidationError

from chap_llm.contracts.xai import SegmentSpan
from tests.factories_xai import make_lime_result, make_run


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


def test_segment_periods_must_cover_each_lag_once():
    spans = [SegmentSpan(lag=lag, first_period="2024-01", last_period="2024-06") for lag in (0, 0, 2)]
    with pytest.raises(ValidationError, match="lags 0..n-1"):
        make_lime_result(segment_periods=spans)


@pytest.mark.parametrize("field,value", [("runs", []), ("horizon", 0)])
def test_no_runs_or_a_horizon_below_one_is_rejected(field, value):
    with pytest.raises(ValidationError):
        make_lime_result(**{field: value})
