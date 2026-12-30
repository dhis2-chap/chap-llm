"""The per-result-type part of the eval harness (evals/result_types.py) and the XAI inputs."""

import shutil
from dataclasses import replace

import pytest

from chap_llm.llm.example_data import file_sha256
from evals.inputs import INPUTS, inputs_of
from evals.result_types import RESULT_TYPES, Input, as_input, facts_for, result_type_of
from evals.signal_policies import POLICIES

XAI_INPUTS = inputs_of("xai")


def test_one_file_input_keeps_its_file_hash_so_earlier_runs_still_match():
    item = INPUTS["laos_small"]
    assert item.sha256() == file_sha256(item.path)


def test_an_xai_input_reads_its_seed_files_and_its_dataset():
    names = [path.name for path in INPUTS["xai_multistep"].files()]
    assert names == [f"seed_{n}.json" for n in range(5)] + ["lao_admin1_monthly_names_bokeo.csv"]
    assert [path.name for path in INPUTS["xai_multistep_2seeds"].files()][:2] == ["seed_0.json", "seed_1.json"]


def test_fewer_seeds_is_another_input_version():
    hashes = {INPUTS[name].sha256() for name in ("xai_multistep", "xai_multistep_1seed", "xai_multistep_2seeds")}
    assert len(hashes) == 3


def test_a_changed_seed_file_changes_the_input_hash(tmp_path):
    folder = tmp_path / "multistep"
    shutil.copytree(INPUTS["xai_multistep"].path, folder)
    item = Input("xai", folder, dataset=INPUTS["xai_multistep"].dataset)
    before = item.sha256()
    (folder / "seed_3.json").write_text((folder / "seed_3.json").read_text() + " ")
    assert item.sha256() != before


def test_a_bare_path_is_an_evaluation_input():
    assert as_input(INPUTS["laos_small"].path) == INPUTS["laos_small"]


def test_records_from_before_xai_are_evaluation():
    assert result_type_of({"input": "laos_small"}) == "evaluation"
    assert result_type_of({"result_type": "xai"}) == "xai"


@pytest.mark.parametrize("name, n_seeds, has_drivers, caveat", [
    ("xai_minimalist", 5, True, None),
    ("xai_multistep", 5, True, "weak_surrogate_fit"),
    ("xai_multistep_1seed", 1, False, "single_run"),
    ("xai_multistep_2seeds", 2, False, "too_few_runs"),
    ("xai_minimalist_undeclared_driver", 5, True, "unused_inputs_weighted"),
    ("xai_minimalist_declared_not_covered", 5, True, "declared_inputs_not_explained"),
    ("xai_synthetic_no_main_driver", 5, False, "no_main_driver"),
    ("xai_synthetic_too_few_features", 5, False, "too_few_features"),
])
def test_each_xai_input_gives_the_facts_it_is_there_for(name, n_seeds, has_drivers, caveat):
    facts = facts_for(XAI_INPUTS[name], "epidemiologist")
    assert facts["result_type"] == "xai" and facts["n_seeds"] == n_seeds
    assert bool(facts["main_drivers"]) is has_drivers
    if caveat:
        assert caveat in facts["caveats"]


@pytest.mark.parametrize("name, horizon, drivers, fit", [
    ("xai_minimalist_savannakhet", 1, [("temperature", "down"), ("rainfall", "down")], "good"),
    ("xai_minimalist_vientiane", 1, [("temperature", "down"), ("rainfall", "down")], "good"),
    ("xai_minimalist_bokeo_h2", 2, [("temperature in forecast period 2", "up")], "good"),
    ("xai_multistep_savannakhet", 1, [("cases in 2009-04 to 2010-12", "up"), ("temperature", "down")], "weak"),
    ("xai_multistep_vientiane_capital", 1, [("cases in 2009-04 to 2010-12", "up"), ("rainfall", "down")], "good"),
    ("xai_multistep_bokeo_h2", 2, [("temperature in 2009-04 to 2010-12", "down")], "weak"),
])
def test_each_new_lime_run_gives_its_horizon_drivers_and_fit(name, horizon, drivers, fit):
    facts = facts_for(XAI_INPUTS[name], "epidemiologist")
    assert facts["n_seeds"] == 5 and facts["forecast"]["horizon"] == horizon
    assert [(d["name"], d["direction"]) for d in facts["main_drivers"]] == drivers
    assert facts["surrogate_fit"]["status"] == fit
    assert ("weak_surrogate_fit" in facts["caveats"]) is (fit == "weak")


@pytest.mark.parametrize("result_type", list(RESULT_TYPES))
def test_the_judge_rules_explain_every_error_type(result_type):
    kind = RESULT_TYPES[result_type]
    assert kind.error_types[-1] == "other"
    for error_type in kind.error_types:
        assert f'"{error_type}":' in kind.error_type_rules, error_type


def test_judged_with_no_driver_is_an_empty_list_and_not_judged_is_null():
    assert facts_for(XAI_INPUTS["xai_synthetic_no_main_driver"], "decision_maker")["main_drivers"] == []
    assert facts_for(XAI_INPUTS["xai_synthetic_too_few_features"], "decision_maker")["main_drivers"] is None


def test_the_declared_inputs_are_part_of_the_input_version():
    plain = INPUTS["xai_minimalist"]
    declared = INPUTS["xai_minimalist_undeclared_driver"]
    assert plain.files() == declared.files()
    assert len({plain.sha256(), declared.sha256(), INPUTS["xai_minimalist_declared_not_covered"].sha256()}) == 3


# ── signals ───────────────────────────────────────────────────────────────────

SIGNAL_INPUTS = inputs_of("signal")


@pytest.mark.parametrize("name, raised, percent, margin, strategy, years, caveat", [
    ("signal_clear", True, 78, "clearly_reached", "percentile", 5, None),
    ("signal_just", True, 56, "just_reached", "percentile", 5, "near_limit"),
    ("signal_just_missed", False, 42, "just_below", "percentile", 5, "near_limit"),
    ("signal_clearly_none", False, 7, "clearly_below", "percentile", 5, None),
    ("signal_all_samples", True, 100, "clearly_reached", "percentile", 5, None),
    ("signal_no_samples", False, 0, "clearly_below", "percentile", 5, None),
    ("signal_short_history", True, 72, "clearly_reached", "percentile", 4, "short_baseline"),
    ("signal_not_judged", None, None, None, "c_sum", 0, "not_judged"),
    ("signal_lower_level", True, 66, "clearly_reached", "percentile", 5, None),
    ("signal_two_levels_none", False, 43, "just_below", "percentile", 5, "near_limit"),
    ("signal_seasonal", True, 81, "clearly_reached", "seasonal", 7, None),
    ("signal_c_sum_january", False, 47, "just_below", "c_sum", 4, "near_limit"),
])
def test_each_signal_input_gives_the_facts_it_is_there_for(name, raised, percent, margin, strategy, years, caveat):
    facts = facts_for(SIGNAL_INPUTS[name], "epidemiologist")
    chance = facts["chance"] or {"percent": None, "margin": None}
    assert (facts["signal"]["raised"], chance["percent"], chance["margin"]) == (raised, percent, margin)
    assert (facts["threshold_rule"]["strategy"], facts["threshold_rule"]["baseline_years_used"]) == (strategy, years)
    if caveat:
        assert caveat in facts["caveats"]
    assert ("short_baseline" in facts["caveats"]) is (name == "signal_short_history")


def test_every_signal_input_is_in_the_table_above_and_another_version():
    assert len(SIGNAL_INPUTS) == 12
    assert len({item.sha256() for item in SIGNAL_INPUTS.values()}) == 12


@pytest.mark.parametrize("name, levels", [
    ("signal_lower_level", [("warning", True, "clearly_reached"), ("outbreak", False, "just_below")]),
    ("signal_two_levels_none", [("warning", False, "just_below"), ("outbreak", False, "clearly_below")]),
])
def test_the_inputs_with_two_levels(name, levels):
    facts = facts_for(SIGNAL_INPUTS[name], "epidemiologist")
    assert [(level["name"], level["reached"], level["margin"]) for level in facts["levels"]] == levels


def test_the_forecast_and_the_policy_are_part_of_the_input_version(monkeypatch):
    item = SIGNAL_INPUTS["signal_c_sum_january"]
    before = item.sha256()
    assert replace(item, cell=("Houaphan", "2010-01", 2)).sha256() != before
    assert replace(item, policy="default").sha256() != before
    monkeypatch.setitem(POLICIES, "c_sum", POLICIES["seasonal"])  # the same name, other content
    assert item.sha256() != before


def test_a_signal_input_needs_a_forecast_and_a_policy():
    with pytest.raises(ValueError, match="needs a cell and a policy"):
        facts_for(Input("signal", INPUTS["laos_small"].path), "epidemiologist")
