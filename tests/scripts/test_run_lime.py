"""The helpers of the offline LIME run script (scripts/run_lime.py). The script itself is not
run in tests: a LIME run takes minutes to hours."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_lime.py"
spec = importlib.util.spec_from_file_location("run_lime", SCRIPT)
run_lime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_lime)


@pytest.mark.parametrize("model,stored", [
    ("https://github.com/dhis2-chap/minimalist_example_uv", "https://github.com/dhis2-chap/minimalist_example_uv"),
    ("https://user:token@github.com/org/model?token=x#readme", "https://github.com/org/model"),  # no credentials
    ("http://127.0.0.1:8765", None),                          # a local service address is not stored
    ("/Users/someone/models/minimalist_example_uv", "minimalist_example_uv"),  # a local folder by name only
])
def test_model_source_keeps_no_local_details(model, stored):
    assert run_lime.model_source(model) == stored


def test_lag_inputs_are_the_inputs_with_history_segments():
    coefficients = [("disease_cases_lag_0", 0.5), ("disease_cases_lag_3", 0.1), ("rainfall", -0.4),
                    ("rainfall_fut_2", 0.2)]
    assert run_lime.lag_inputs(coefficients) == ["disease_cases"]


RUN = {"model": "m", "model_name": "m", "model_config": None, "location": "Bokeo", "horizon": 1,
       "params": {"granularity": 10}, "csv": "a.csv", "history": {}}


def write_seeds(folder, seeds, run=RUN):
    for seed in seeds:
        (folder / f"seed_{seed}.json").write_text(json.dumps(run | {"seed": seed}))


def test_an_empty_folder_runs_every_seed(tmp_path):
    assert run_lime.seeds_to_run(tmp_path, [0, 1, 2], RUN) == [0, 1, 2]


def test_a_finished_folder_with_the_same_run_is_left_as_it_is(tmp_path):
    write_seeds(tmp_path, [0, 1, 2])
    assert run_lime.seeds_to_run(tmp_path, [0, 1, 2], RUN) == []


def test_a_restart_into_a_partly_written_folder_is_refused(tmp_path):
    # a restart trains a new model: its seeds would get another training_id
    write_seeds(tmp_path, [0, 1])
    with pytest.raises(SystemExit, match=r"already holds seeds \[0, 1\]"):
        run_lime.seeds_to_run(tmp_path, [0, 1, 2], RUN)


@pytest.mark.parametrize("key,value", [
    ("params", {"granularity": 5}),
    ("model_name", "other_model"),
    ("model_config", {"additional_continuous_covariates": ["rel_humidity"]}),
])
def test_a_finished_folder_of_another_run_is_refused(tmp_path, key, value):
    write_seeds(tmp_path, [0, 1], RUN | {key: value})
    with pytest.raises(SystemExit, match=rf"seed_0.json was written with other \['{key}'\]"):
        run_lime.seeds_to_run(tmp_path, [0, 1], RUN)


def test_a_broken_seed_file_is_refused(tmp_path):
    write_seeds(tmp_path, [0])
    (tmp_path / "seed_1.json").write_text("{")
    with pytest.raises(SystemExit, match="seed_1.json is broken"):
        run_lime.seeds_to_run(tmp_path, [0, 1], RUN)


class FlakyModel:
    def __init__(self, results):
        self.results = list(results)

    def predict(self, *args):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_a_prediction_that_fails_or_returns_none_is_retried():
    model = run_lime.Retrying(FlakyModel([RuntimeError("crash"), None, "forecast"]))
    assert model.predict() == "forecast"


def test_after_the_last_try_none_is_returned_for_explain_to_report():
    assert run_lime.Retrying(FlakyModel([None, None]), tries=2).predict() is None


def test_write_atomically_leaves_only_the_final_file(tmp_path):
    path = tmp_path / "seed_0.json"
    run_lime.write_atomically(path, json.dumps({"seed": 0}))
    assert json.loads(path.read_text()) == {"seed": 0}
    assert [p.name for p in tmp_path.iterdir()] == ["seed_0.json"]


@pytest.mark.parametrize("value,expected", [(0.5, 0.5), (float("nan"), None), (float("inf"), None)])
def test_a_metric_that_is_not_finite_is_stored_as_none(value, expected):
    assert run_lime.finite_or_none(value) == expected
