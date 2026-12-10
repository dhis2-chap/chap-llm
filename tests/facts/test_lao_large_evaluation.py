"""The larger Lao example (tests/data/lao_naive_eval.nc) must cover what the small one cannot.

The small eval.nc has no non-outbreak periods and one horizon, so specificity and the
horizon trend are always unknown. This file exists so the facts, prompts and the eval
harness (CLIM-2178) see judgeable values. If it is regenerated, these must still hold.
"""

from chap_llm.facts import build_evaluation_facts


def test_the_shape_is_as_generated(lao_large_evaluation):
    facts = build_evaluation_facts(lao_large_evaluation, "epidemiologist")
    meta = facts["metadata"]
    assert (meta["n_splits"], meta["max_horizon"], meta["n_locations"]) == (24, 3, 16)


def test_the_provinces_without_case_data_were_left_out(lao_large_evaluation):
    names = {entry["location"] for entry in build_evaluation_facts(lao_large_evaluation, "epidemiologist")["locations"]}
    assert "Vientiane Capital" in names
    assert not names & {"Vientiane", "Xaisomboun"}


def test_specificity_and_the_trend_can_be_judged(lao_large_evaluation):
    facts = build_evaluation_facts(lao_large_evaluation, "epidemiologist")
    outbreaks = facts["outbreak_detection"]
    assert outbreaks["n_outbreaks"] > 0 and outbreaks["n_non_outbreaks"] > 0
    assert outbreaks["specificity_status"] not in {"unknown", "too_few_non_outbreaks"}
    assert outbreaks["sensitivity_status"] not in {"unknown", "too_few_outbreaks"}
    assert facts["horizons"]["trend"] != "unknown"


def test_the_full_baseline_was_used(lao_large_evaluation):
    policy = build_evaluation_facts(lao_large_evaluation, "epidemiologist")["outbreak_detection"]["alert_policy"]
    assert policy["baseline_years_used"] == policy["baseline_years_requested"]


def test_the_model_name_is_not_a_local_path(lao_large_evaluation):
    """chap stores --model-name as given; an absolute path would leak a user name to the LLM."""
    name = build_evaluation_facts(lao_large_evaluation, "epidemiologist")["metadata"]["model_name"]
    assert not name.startswith("/") and "Users" not in name
