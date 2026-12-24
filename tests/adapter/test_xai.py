"""Tests for the XAI adapter, on the real 2026-12-21 LIME runs in tests/data/xai (see its README)."""

import json
import shutil
from pathlib import Path

import pytest

from chap_llm.adapter.xai import explained_history, load_xai, segment_periods
from chap_llm.contracts.xai import LimeSettings
from tests.factories_xai import SETTINGS, make_lime_result

DATA = Path(__file__).parent.parent / "data" / "xai"
MINIMALIST_CSV = DATA / "laos_subset.csv"
MULTISTEP_CSV = DATA / "lao_admin1_monthly_names_bokeo.csv"


def load_example(example: str, **kw):
    if example == "minimalist":
        return load_xai(DATA / "minimalist", dataset=MINIMALIST_CSV, **kw)
    return load_xai(DATA / "multistep", dataset=MULTISTEP_CSV, **kw)


def copy_seeds(tmp_path: Path, example: str = "minimalist") -> Path:
    folder = tmp_path / example
    shutil.copytree(DATA / example, folder)
    return folder


def edit_seed(folder: Path, number: int, **changes) -> None:
    """Change keys in the file seed_<number>.json."""
    path = folder / f"seed_{number}.json"
    record = json.loads(path.read_text())
    record.update(changes)
    path.write_text(json.dumps(record))


def spans_of(result, name="disease_cases"):
    return [(s.lag, s.first_period, s.last_period) for s in result.segment_periods[name]]


# ── the real examples ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("example", ["minimalist", "multistep"])
def test_example_loads_with_its_forecast_and_settings(example):
    result = load_example(example)
    assert result.location == "Bokeo"
    assert result.horizon == 1
    assert result.settings == SETTINGS
    assert [run.seed for run in result.runs] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("example", ["minimalist", "multistep"])
def test_weights_match_the_factory(example):
    loaded = load_example(example)
    expected = make_lime_result(example)
    for got, want in zip(loaded.runs, expected.runs, strict=True):
        assert got.seed == want.seed
        assert got.surrogate_r2 == pytest.approx(want.surrogate_r2, abs=5e-4)
        assert got.effective_n == pytest.approx(want.effective_n, abs=0.05)
        for field in ("delta_eloss", "auc_top_k", "auc_bottom_k"):
            assert getattr(got, field) == pytest.approx(getattr(want, field), abs=5e-3)
        got_weights = {w.feature: w for w in got.weights}
        want_weights = {w.feature: w for w in want.weights}
        assert got_weights.keys() == want_weights.keys()
        for feature, w in want_weights.items():
            g = got_weights[feature]
            assert (g.input, g.lag, g.future_step) == (w.input, w.lag, w.future_step)
            assert g.coefficient == pytest.approx(w.coefficient, abs=5e-4)


@pytest.mark.parametrize("example", ["minimalist", "multistep"])
def test_segment_periods_match_the_known_spans(example):
    loaded = load_example(example)
    expected = make_lime_result(example)
    assert loaded.segment_periods.keys() == {"disease_cases"}
    assert spans_of(loaded) == spans_of(expected)


def test_minimalist_lag_0_is_the_last_nine_months():
    assert spans_of(load_example("minimalist"))[0] == (0, "2012-04", "2012-12")
    assert spans_of(load_example("minimalist"))[-1] == (9, "2010-01", "2010-03")


def test_multistep_lag_0_is_the_last_21_months():
    assert spans_of(load_example("multistep"))[0] == (0, "2009-04", "2010-12")
    assert spans_of(load_example("multistep"))[-1] == (9, "1998-01", "1999-03")


def test_model_name_and_training_data_come_from_the_files():
    minimalist = load_example("minimalist")
    assert minimalist.model_name == "minimalist_example_uv"
    assert minimalist.training_data is None  # the minimalist files do not name the CSV
    assert minimalist.model_version is None
    multistep = load_example("multistep")
    assert multistep.training_data == "lao_admin1_monthly_names.csv"


def test_caller_metadata_overrides_the_files():
    result = load_example(
        "minimalist", model_version="5cd8a12", training_data="chap-core example_data/laos_subset.csv",
        features_used_by_model=["rainfall", "mean_temperature"], target="disease_cases",
    )
    assert result.model_version == "5cd8a12"
    assert result.training_data == "chap-core example_data/laos_subset.csv"
    assert result.features_used_by_model == ["rainfall", "mean_temperature"]


def test_features_used_by_model_is_none_by_default():
    assert load_example("minimalist").features_used_by_model is None


def test_requested_seeds_only():
    result = load_xai(DATA / "minimalist", seeds=[1, 3], dataset=MINIMALIST_CSV)
    assert [run.seed for run in result.runs] == [1, 3]


# ── segment periods: stored, unknown, other segmenters ────────────────────────

def test_without_dataset_segment_periods_are_none():
    assert load_xai(DATA / "minimalist").segment_periods is None


def test_stored_segment_periods_are_used_without_a_dataset(tmp_path):
    folder = copy_seeds(tmp_path)
    stored = {"disease_cases": [[lag, first, last] for lag, first, last in spans_of(load_example("minimalist"))]}
    for seed in range(5):
        edit_seed(folder, seed, segment_periods=stored)
    result = load_xai(folder)
    assert spans_of(result) == spans_of(load_example("minimalist"))


def test_other_segmenter_leaves_segment_periods_none(tmp_path):
    folder = copy_seeds(tmp_path)
    for seed in range(5):
        record = json.loads((folder / f"seed_{seed}.json").read_text())
        edit_seed(folder, seed, params=record["params"] | {"segmenter_name": "sax"})
    result = load_xai(folder, dataset=MINIMALIST_CSV)
    assert result.settings.segmenter == "sax"
    assert result.segment_periods is None


def test_segment_periods_with_last_n():
    spans = segment_periods(MINIMALIST_CSV, "Bokeo", ["disease_cases"], SETTINGS, last_n=20)["disease_cases"]
    # the last 20 months (2011-05 to 2012-12), 10 segments of 2
    assert (spans[0].first_period, spans[0].last_period) == ("2012-11", "2012-12")
    assert (spans[-1].first_period, spans[-1].last_period) == ("2011-05", "2011-06")


def test_segment_periods_are_the_same_for_every_input_with_uniform():
    periods = segment_periods(MINIMALIST_CSV, "Bokeo", ["disease_cases", "rainfall"], SETTINGS)
    assert periods["disease_cases"] == periods["rainfall"]


def test_segment_periods_unknown_location_fails():
    with pytest.raises(ValueError, match="Vientiane"):
        segment_periods(MINIMALIST_CSV, "Vientiane", ["disease_cases"], SETTINGS)


def test_segment_periods_other_segmenter_is_none():
    settings = LimeSettings(**(SETTINGS.model_dump() | {"segmenter": "nn"}))
    assert segment_periods(MINIMALIST_CSV, "Bokeo", ["disease_cases"], settings) is None


# ── parts from chap-core's parser ─────────────────────────────────────────────

def test_future_features_get_future_steps(tmp_path):
    folder = copy_seeds(tmp_path)
    coefficients = [["rainfall_fut_1", -1.0], ["rainfall_fut_2", -0.5], ["disease_cases_lag_0", 0.3]]
    for seed in range(5):
        edit_seed(folder, seed, horizon=2, coefficients=coefficients)
    weights = {w.feature: w for w in load_xai(folder).runs[0].weights}
    assert (weights["rainfall_fut_2"].input, weights["rainfall_fut_2"].future_step) == ("rainfall", 2)
    assert weights["rainfall_fut_2"].lag is None
    assert (weights["disease_cases_lag_0"].input, weights["disease_cases_lag_0"].lag) == ("disease_cases", 0)


def test_repeated_feature_in_one_seed_fails(tmp_path):
    folder = copy_seeds(tmp_path)
    edit_seed(folder, 0, coefficients=[["rainfall", -1.0], ["rainfall", -0.9]])
    with pytest.raises(ValueError, match="once per run"):
        load_xai(folder)


# ── bad input fails clearly ───────────────────────────────────────────────────

def test_missing_seed_file_fails():
    with pytest.raises(FileNotFoundError, match="seed_5.json"):
        load_xai(DATA / "minimalist", seeds=[0, 1, 2, 3, 4, 5])


def test_missing_folder_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="No LIME results folder"):
        load_xai(tmp_path / "nowhere")


def test_empty_folder_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="No seed_"):
        load_xai(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [("location", "Savannakhet"), ("horizon", 2), ("model", "another_model"),
     ("params", {"granularity": 5})],
)
def test_seeds_that_disagree_fail(tmp_path, key, value):
    folder = copy_seeds(tmp_path)
    edit_seed(folder, 3, **{key: value})
    with pytest.raises(ValueError, match=f"disagree on '{key}'"):
        load_xai(folder)


def test_file_name_and_seed_must_match(tmp_path):
    folder = copy_seeds(tmp_path)
    edit_seed(folder, 2, seed=7)
    with pytest.raises(ValueError, match="seed_2.json holds seed 7"):
        load_xai(folder)


def test_missing_key_fails(tmp_path):
    folder = copy_seeds(tmp_path)
    path = folder / "seed_0.json"
    record = json.loads(path.read_text())
    del record["coefficients"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="coefficients"):
        load_xai(folder)


def test_missing_r2_fails(tmp_path):
    folder = copy_seeds(tmp_path)
    edit_seed(folder, 0, metrics={"n_eff": 298.0})
    with pytest.raises(ValueError, match="return_metrics"):
        load_xai(folder)


def test_missing_lime_setting_fails(tmp_path):
    folder = copy_seeds(tmp_path)
    for seed in range(5):
        edit_seed(folder, seed, params={"granularity": 10})
    with pytest.raises(ValueError, match="num_perturbations"):
        load_xai(folder)


def test_invalid_json_fails(tmp_path):
    folder = copy_seeds(tmp_path)
    (folder / "seed_1.json").write_text("{not json")
    with pytest.raises(ValueError, match="seed_1.json is not valid JSON"):
        load_xai(folder)


def test_service_address_as_model_name_fails(tmp_path):
    """The spike script stored the chapkit service address as the model; it must not reach the LLM."""
    folder = copy_seeds(tmp_path, "multistep")
    for number in range(5):
        edit_seed(folder, number, model="http://127.0.0.1:8765")
    with pytest.raises(ValueError, match="model_name"):
        load_xai(folder)


def test_location_not_in_dataset_fails(tmp_path):
    lines = MINIMALIST_CSV.read_text().splitlines()
    without_bokeo = tmp_path / "no_bokeo.csv"
    without_bokeo.write_text("\n".join(line for line in lines if "Bokeo" not in line) + "\n")
    with pytest.raises(ValueError, match="'Bokeo' is not in the dataset"):
        load_xai(DATA / "minimalist", dataset=without_bokeo)

# ── review fixes (PR 20) ──────────────────────────────────────────────────────

MINIMALIST_HISTORY = {"first_period": "2010-01", "last_period": "2012-12", "n_periods": 36}


def test_a_dataset_matching_the_recorded_history_is_used(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, history=MINIMALIST_HISTORY)
    result = load_xai(folder, dataset=MINIMALIST_CSV)
    assert spans_of(result)[0] == (0, "2012-04", "2012-12")


def test_a_dataset_that_does_not_match_the_recorded_history_fails(tmp_path):
    """A later or different CSV would cut other rows and name the wrong months as recent."""
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, history=MINIMALIST_HISTORY | {"last_period": "2013-06", "n_periods": 42})
    with pytest.raises(ValueError, match="does not match the run's history"):
        load_xai(folder, dataset=MINIMALIST_CSV)


def test_seeds_from_different_trainings_fail(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, training_id="a" if number < 3 else "b")
    with pytest.raises(ValueError, match="disagree on 'training_id'"):
        load_xai(folder)


def test_an_empty_seed_list_fails_clearly():
    with pytest.raises(ValueError, match="seeds is empty"):
        load_xai(DATA / "minimalist", seeds=[])


def test_seed_files_are_read_in_number_order(tmp_path):
    folder = copy_seeds(tmp_path)
    record = json.loads((folder / "seed_0.json").read_text())
    for number in range(5, 12):
        (folder / f"seed_{number}.json").write_text(json.dumps(record | {"seed": number}))
    assert [run.seed for run in load_xai(folder).runs] == list(range(12))


def test_a_nan_optional_metric_becomes_none(tmp_path):
    folder = copy_seeds(tmp_path)
    record = json.loads((folder / "seed_0.json").read_text())
    edit_seed(folder, 0, metrics=record["metrics"] | {"delta_eloss": float("nan")})
    assert load_xai(folder).runs[0].delta_eloss is None


def test_a_nan_r2_fails_clearly(tmp_path):
    folder = copy_seeds(tmp_path)
    record = json.loads((folder / "seed_0.json").read_text())
    edit_seed(folder, 0, metrics=record["metrics"] | {"r2": float("nan")})
    with pytest.raises(ValueError, match=r"lacks finite metrics \['r2'\]"):
        load_xai(folder)


def test_a_boolean_r2_fails_clearly(tmp_path):
    """true is an int in Python; it must not load as a perfect fit of 1.0."""
    folder = copy_seeds(tmp_path)
    record = json.loads((folder / "seed_0.json").read_text())
    edit_seed(folder, 0, metrics=record["metrics"] | {"r2": True})
    with pytest.raises(ValueError, match=r"lacks finite metrics \['r2'\]"):
        load_xai(folder)


def test_explained_history_is_the_location_after_last_n():
    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

    dataset = DataSet.from_csv(MINIMALIST_CSV)
    assert explained_history(dataset, "Bokeo") == MINIMALIST_HISTORY
    assert explained_history(dataset, "Bokeo", 12) == {"first_period": "2012-01", "last_period": "2012-12", "n_periods": 12}


def test_a_feature_name_chap_core_cannot_split_names_the_file(tmp_path):
    folder = copy_seeds(tmp_path)
    record = json.loads((folder / "seed_2.json").read_text())
    edit_seed(folder, 2, coefficients=record["coefficients"] + [["cases_lag_mean", 0.01]])
    with pytest.raises(ValueError, match="seed_2.json: feature 'cases_lag_mean'"):
        load_xai(folder, seeds=[2])


# ── the model's target (PR 21) ────────────────────────────────────────────────

def test_the_target_comes_from_the_run_script_record(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, model_declares={"target": "disease_cases", "required_covariates": []})
    assert load_xai(folder).target == "disease_cases"


def test_the_target_can_be_passed_and_is_none_when_unknown():
    assert load_xai(DATA / "minimalist").target is None
    assert load_xai(DATA / "minimalist", target="disease_cases").target == "disease_cases"


def test_seed_files_that_disagree_on_the_target_fail(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, model_declares={"target": "disease_cases" if number else "other"})
    with pytest.raises(ValueError, match="disagree on the model's target"):
        load_xai(folder)


def test_none_switches_the_target_off_even_when_the_files_declare_one(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, model_declares={"target": "disease_cases"})
    assert load_xai(folder, target=None).target is None


@pytest.mark.parametrize("declares,match", [
    (["disease_cases"], "model_declares must be an object"),
    ({"target": 3}, "model_declares.target must be a non-empty string"),
])
def test_a_malformed_model_declares_names_the_file(tmp_path, declares, match):
    folder = copy_seeds(tmp_path)
    edit_seed(folder, 0, model_declares=declares)
    with pytest.raises(ValueError, match=f"seed_0.json: {match}"):
        load_xai(folder)


def test_files_with_and_without_a_target_disagree(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(1, 5):
        edit_seed(folder, number, model_declares={"target": "disease_cases"})
    with pytest.raises(ValueError, match="disagree on the model's target"):
        load_xai(folder)


def test_an_empty_target_names_the_file(tmp_path):
    folder = copy_seeds(tmp_path)
    edit_seed(folder, 0, model_declares={"target": " "})
    with pytest.raises(ValueError, match="seed_0.json: model_declares.target must be a non-empty string"):
        load_xai(folder)


def test_a_declared_list_without_a_target_fails():
    """Old seed files hold no target: the caller must pass it with the model's inputs."""
    with pytest.raises(ValueError, match="needs target too"):
        load_example("minimalist", features_used_by_model=["rainfall", "mean_temperature"])


def test_a_given_target_must_match_the_seed_files(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, model_declares={"target": "disease_cases"})
    with pytest.raises(ValueError, match="does not match the seed files' target"):
        load_xai(folder, target="rainfall")


def test_none_does_not_read_a_broken_target_in_the_files(tmp_path):
    folder = copy_seeds(tmp_path)
    edit_seed(folder, 0, model_declares={"target": ""})
    assert load_xai(folder, target=None).target is None


def test_a_files_target_that_names_no_input_is_not_known(tmp_path, caplog):
    # chap-core's LIME explains disease_cases, whatever the template's target is
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, model_declares={"target": "incidence"})
    with caplog.at_level("WARNING"):
        assert load_xai(folder).target is None
    assert "'incidence' is not an input of the explanation" in caplog.text


def test_a_given_target_that_names_no_input_still_fails():
    with pytest.raises(ValueError, match="not an input of the explanation"):
        load_xai(DATA / "minimalist", target="incidence")


def test_a_given_target_is_used_when_the_files_target_names_no_input(tmp_path):
    folder = copy_seeds(tmp_path)
    for number in range(5):
        edit_seed(folder, number, model_declares={"target": "incidence"})
    result = load_xai(folder, features_used_by_model=["rainfall"], target="disease_cases")
    assert result.target == "disease_cases"
    with pytest.raises(ValueError, match="needs target too"):
        load_xai(folder, features_used_by_model=["rainfall"])
