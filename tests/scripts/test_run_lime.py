"""The helpers of the offline LIME run script (scripts/run_lime.py). The script itself is not
run in tests: a LIME run takes minutes to hours."""

import importlib.util
import json
from pathlib import Path

import pytest

from tests.adapter.test_xai import MINIMALIST_CSV

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_lime.py"
spec = importlib.util.spec_from_file_location("run_lime", SCRIPT)
run_lime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_lime)


@pytest.mark.parametrize("model,stored", [
    ("https://github.com/dhis2-chap/minimalist_example_uv", "https://github.com/dhis2-chap/minimalist_example_uv"),
    ("http://127.0.0.1:8765", None),                          # a local service address is not stored
    ("/Users/someone/models/minimalist_example_uv", "minimalist_example_uv"),  # a local folder by name only
])
def test_model_source_keeps_no_local_details(model, stored):
    assert run_lime.model_source(model) == stored


def test_lag_inputs_are_the_inputs_with_history_segments():
    coefficients = [("disease_cases_lag_0", 0.5), ("disease_cases_lag_3", 0.1), ("rainfall", -0.4),
                    ("rainfall_fut_2", 0.2)]
    assert run_lime.lag_inputs(coefficients) == ["disease_cases"]


def test_history_is_the_explained_location_after_last_n():
    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

    dataset = DataSet.from_csv(MINIMALIST_CSV)
    assert run_lime.history(dataset, "Bokeo", None) == {"first_period": "2010-01", "last_period": "2012-12", "n_periods": 36}
    assert run_lime.history(dataset, "Bokeo", 12) == {"first_period": "2012-01", "last_period": "2012-12", "n_periods": 12}


def test_a_seed_written_with_other_settings_is_not_skipped():
    expected = {"location": "Bokeo", "horizon": 1, "params": {"granularity": 10}, "csv": "a.csv", "history": {}}
    run_lime.check_resumable(dict(expected), expected, "seed_0.json")
    with pytest.raises(SystemExit, match=r"seed_0.json was written with other \['params'\]"):
        run_lime.check_resumable(expected | {"params": {"granularity": 5}}, expected, "seed_0.json")


def test_write_atomically_leaves_only_the_final_file(tmp_path):
    path = tmp_path / "seed_0.json"
    run_lime.write_atomically(path, json.dumps({"seed": 0}))
    assert json.loads(path.read_text()) == {"seed": 0}
    assert [p.name for p in tmp_path.iterdir()] == ["seed_0.json"]


@pytest.mark.parametrize("value,expected", [(0.5, 0.5), (float("nan"), None), (float("inf"), None)])
def test_a_metric_that_is_not_finite_is_stored_as_none(value, expected):
    assert run_lime.finite_or_none(value) == expected
