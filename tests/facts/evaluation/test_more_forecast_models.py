"""Two more Chap forecast models on the same Lao data and backtest as lao_naive_eval.nc.

Only the model differs, so the eval harness (CLIM-2178) sees other fact patterns: the
naive model always gives a stable trend and underestimates. If a file is regenerated,
these must still hold. See tests/data/README.md.
"""

from pathlib import Path

import pytest

from chap_llm.facts import build_evaluation_facts

MODELS = ["lao_seasonal_median_evaluation", "lao_simple_multistep_evaluation"]


def facts(request, fixture):
    return build_evaluation_facts(request.getfixturevalue(fixture), "epidemiologist")


@pytest.mark.parametrize("fixture", MODELS)
def test_the_data_and_backtest_are_the_naive_models(request, fixture, lao_large_evaluation):
    naive = build_evaluation_facts(lao_large_evaluation, "epidemiologist")
    other = facts(request, fixture)
    for key in ("n_splits", "max_horizon", "n_locations"):
        assert other["metadata"][key] == naive["metadata"][key], key
    assert [x["location"] for x in other["locations"]] == [x["location"] for x in naive["locations"]]


@pytest.mark.parametrize("fixture", MODELS)
def test_the_outbreaks_are_the_same_because_they_come_from_the_reported_cases(request, fixture, lao_large_evaluation):
    """An outbreak is decided from the reported cases alone; the forecast plays no part."""
    naive = build_evaluation_facts(lao_large_evaluation, "epidemiologist")["outbreak_detection"]
    other = facts(request, fixture)["outbreak_detection"]
    for key in ("n_outbreaks", "n_non_outbreaks", "n_evaluated", "alert_policy"):
        assert other[key] == naive[key], key


@pytest.mark.parametrize("fixture, name, version", [
    ("lao_seasonal_median_evaluation", "builtin:seasonal_median", "3"),
    ("lao_simple_multistep_evaluation", "chapkit_simple_multistep_model", "0.1.5"),
])
def test_the_model_name_and_version_are_meaningful(request, fixture, name, version):
    """chap stored the local service address for Simple Multistep; it was rewritten to the
    marketplace name, so the LLM never sees an address or a path."""
    metadata = facts(request, fixture)["metadata"]
    assert (metadata["model_name"], metadata["model_version"]) == (name, version)


def test_the_seasonal_median_is_cautious(lao_seasonal_median_evaluation):
    outbreaks = build_evaluation_facts(lao_seasonal_median_evaluation, "epidemiologist")["outbreak_detection"]
    assert (outbreaks["sensitivity_status"], outbreaks["specificity_status"]) == ("low", "high")


def test_the_covariate_model_overestimates_and_gets_worse_further_ahead(lao_simple_multistep_evaluation):
    f = build_evaluation_facts(lao_simple_multistep_evaluation, "epidemiologist")
    assert f["calibration"]["bias"] == "overestimates"
    assert f["horizons"]["trend"] == "degrades_with_horizon"
    assert f["outbreak_detection"]["sensitivity_status"] == "high"


LOCAL_TRACES = (b"127.0.0.1", b"localhost", b"0.0.0.0", b"192.168.", b"/Users/", b"/home/")


def test_no_file_holds_a_local_address_or_path():
    """chap stores the address of a chapkit service in the file; it was replaced. The bytes
    are checked, not only the attributes: netCDF keeps a replaced attribute's old bytes."""
    data = Path(__file__).parents[2] / "data"
    for name in ("lao_naive_eval.nc", "lao_seasonal_median_eval.nc", "lao_simple_multistep_eval.nc"):
        content = (data / name).read_bytes()
        for trace in LOCAL_TRACES:
            assert trace not in content, (name, trace)


@pytest.mark.parametrize("fixture", ["lao_large_evaluation", *MODELS])
def test_the_model_name_the_llm_gets_is_not_an_address(request, fixture):
    name = facts(request, fixture)["metadata"]["model_name"]
    assert "://" not in name, name
