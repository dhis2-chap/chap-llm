"""build_evaluation_facts: audience filtering, caveats, privacy, and the Laos
end-to-end check. Hand-made results cover edge cases; the Laos example
(tests/data/) checks that real chap-core output flows through."""

import json

import pytest

from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts import build_evaluation_facts
from tests.factories import make_result


# ── Exact keys per audience (any other key is a disclosure leak) ──────────────

_COMMON_TOP = {"audience", "result_type", "metadata", "accuracy", "calibration",
               "outbreak_detection", "caveats"}
_OUTBREAK_STATUS = {"sensitivity_status", "specificity_status", "alert_policy"}
_OUTBREAK_COUNTS = {"n_outbreaks", "n_non_outbreaks", "n_alerts", "n_evaluated", "counts"}
_OUTBREAK_RATES = {"sensitivity", "specificity"}

EXPECTED_KEYS = {
    "epidemiologist": (
        _COMMON_TOP | {"interval_coverage", "horizons", "locations"},
        _OUTBREAK_STATUS | _OUTBREAK_COUNTS | _OUTBREAK_RATES | {"sensitivity_percent", "specificity_percent"},
    ),
    "district_health_officer": (_COMMON_TOP, _OUTBREAK_STATUS | _OUTBREAK_COUNTS | _OUTBREAK_RATES),
    "decision_maker": (_COMMON_TOP, _OUTBREAK_STATUS),
}


@pytest.mark.parametrize("audience", AUDIENCES)
def test_facts_have_exactly_the_expected_keys(audience):
    top, outbreak = EXPECTED_KEYS[audience]
    facts = build_evaluation_facts(make_result(), audience)
    assert set(facts) == top
    assert set(facts["outbreak_detection"]) == outbreak
    assert set(facts["metadata"]) == {
        "model_name", "model_version", "n_splits", "max_horizon", "n_locations"
    }


@pytest.mark.parametrize("audience", ["district_health_officer", "decision_maker"])
def test_non_epidemiologist_sections_are_class_only(audience):
    facts = build_evaluation_facts(make_result(), audience)
    assert set(facts["accuracy"]) == {"error_level"}
    assert set(facts["calibration"]) == {"bias"}


def test_unknown_audience_raises():
    with pytest.raises(ValueError):
        build_evaluation_facts(make_result(), "journalist")


# ── Values each audience gets ─────────────────────────────────────────────────

def test_epidemiologist_gets_numbers_and_counts():
    f = build_evaluation_facts(make_result(), "epidemiologist")
    assert f["accuracy"]["crps"] == 10.0
    assert f["outbreak_detection"]["counts"] == {"tp": 8, "fp": 2, "fn": 2, "tn": 18}
    assert f["outbreak_detection"]["n_outbreaks"] == 10


def test_officer_gets_rates_and_counts_but_no_metric_numbers():
    f = build_evaluation_facts(make_result(), "district_health_officer")
    ob = f["outbreak_detection"]
    assert ob["sensitivity"] == 0.8 and ob["n_alerts"] == 10 and ob["n_evaluated"] == 30


def test_decision_maker_gets_statuses_only():
    ob = build_evaluation_facts(make_result(), "decision_maker")["outbreak_detection"]
    assert ob["sensitivity_status"] == "high" and ob["specificity_status"] == "high"


def test_alert_policy_detail_depends_on_audience():
    for aud in ("epidemiologist", "district_health_officer"):
        pol = build_evaluation_facts(make_result(), aud)["outbreak_detection"]["alert_policy"]
        assert pol["strategy"] == "percentile" and pol["baseline_years_used"] == 5
        assert pol["quantile"] == 0.75 and pol["exceedance_threshold"] == 0.5
    pol = build_evaluation_facts(make_result(), "decision_maker")["outbreak_detection"]["alert_policy"]
    assert set(pol) == {"strategy", "baseline_years_requested", "baseline_years_used"}


def test_class_agrees_with_the_rounded_number_shown():
    # 0.2996 is shown as 0.3, which is not below 0.3
    f = build_evaluation_facts(make_result(global_kw={"crps_norm": 0.2996}), "epidemiologist")
    assert f["accuracy"]["crps_norm"] == 0.3 and f["accuracy"]["error_level"] == "moderate_error"


# ── Unknown / too few / caveats ───────────────────────────────────────────────

def test_specificity_none_gives_unknown_and_caveat():
    facts = build_evaluation_facts(make_result(tp=6, fp=0, fn=0, tn=0), "epidemiologist")
    ob = facts["outbreak_detection"]
    assert ob["specificity"] is None
    assert ob["specificity_status"] == "unknown"
    assert "no_non_outbreaks" in facts["caveats"]


def test_few_outbreaks_flagged():
    facts = build_evaluation_facts(make_result(tp=2, fp=1, fn=1, tn=20), "district_health_officer")
    assert facts["outbreak_detection"]["sensitivity_status"] == "too_few_outbreaks"
    assert "few_outbreaks" in facts["caveats"]


def test_short_baseline_and_missing_version_caveats():
    facts = build_evaluation_facts(make_result(baseline_used=2, version=None), "decision_maker")
    assert {"short_baseline", "model_version_unknown"} <= set(facts["caveats"])
    assert facts["metadata"]["model_version"] is None


def test_missing_crps_norm_gives_unknown_error_level_and_caveat():
    facts = build_evaluation_facts(make_result(global_kw={"crps_norm": None}), "decision_maker")
    assert facts["accuracy"]["error_level"] == "unknown"
    assert "accuracy_unclassified" in facts["caveats"]


@pytest.mark.parametrize("audience", AUDIENCES)
def test_backtest_only_and_unvalidated_caveats_for_every_audience(audience):
    caveats = build_evaluation_facts(make_result(), audience)["caveats"]
    assert {"backtest_only", "thresholds_unvalidated"} <= set(caveats)


def test_thresholds_unvalidated_caveat_goes_away_once_bands_are_validated(monkeypatch):
    # patch through the name the classifiers use; do not import the private module
    from chap_llm.facts import evaluation
    monkeypatch.setattr(evaluation.t, "BANDS_VALIDATED", True)
    caveats = build_evaluation_facts(make_result(), "epidemiologist")["caveats"]
    assert "thresholds_unvalidated" not in caveats


# ── Privacy and serialization ─────────────────────────────────────────────────

@pytest.mark.parametrize("audience", ["district_health_officer", "decision_maker"])
def test_location_names_only_reach_the_epidemiologist(audience):
    names = ("Vientiane", "Attapeu")
    dumped = json.dumps(build_evaluation_facts(make_result(locations=names), audience))
    assert not any(name in dumped for name in names)


def test_epidemiologist_locations_use_real_names_sorted():
    f = build_evaluation_facts(make_result(), "epidemiologist")
    assert [l["location"] for l in f["locations"]] == ["Attapeu", "Vientiane"]


def test_facts_are_json_serializable_and_rounded():
    f = build_evaluation_facts(make_result(global_kw={"crps": 1 / 3}), "epidemiologist")
    assert json.loads(json.dumps(f)) == f
    assert f["accuracy"]["crps"] == 0.333


# ── End to end on real Laos data ──────────────────────────────────────────────

def test_laos_known_quirks_surface_as_caveats(laos_evaluation):
    for audience in AUDIENCES:  # every audience builds on real data
        assert build_evaluation_facts(laos_evaluation, audience)["audience"] == audience
    f = build_evaluation_facts(laos_evaluation, "epidemiologist")
    assert f["outbreak_detection"]["specificity_status"] == "unknown"
    assert {"short_baseline", "no_non_outbreaks", "few_splits"} <= set(f["caveats"])


def test_laos_epidemiologist_locations_match_the_data(laos_evaluation):
    f = build_evaluation_facts(laos_evaluation, "epidemiologist")
    assert [l["location"] for l in f["locations"]] == sorted(laos_evaluation.locations)


def test_coverage_is_also_given_as_a_percentage_computed_by_code(laos_evaluation):
    coverage = build_evaluation_facts(laos_evaluation, "epidemiologist")["interval_coverage"]
    assert coverage["coverage_10_90"] == 0.833 and coverage["coverage_10_90_percent"] == 83.3
    assert coverage["coverage_10_90_nominal_percent"] == 80.0
    assert coverage["coverage_25_75_nominal_percent"] == 50.0


def test_a_missing_coverage_has_no_percentage(laos_evaluation):
    result = laos_evaluation.model_copy(update={"global_metrics": laos_evaluation.global_metrics.model_copy(update={"coverage_10_90": None})})
    coverage = build_evaluation_facts(result, "epidemiologist")["interval_coverage"]
    assert coverage["coverage_10_90_percent"] is None


def test_sensitivity_and_specificity_percentages_only_for_the_epidemiologist(laos_evaluation):
    epi = build_evaluation_facts(laos_evaluation, "epidemiologist")["outbreak_detection"]
    assert epi["sensitivity"] == 0.833 and epi["sensitivity_percent"] == 83.3
    assert epi["specificity"] is None and epi["specificity_percent"] is None  # no non-outbreaks in laos_small
    dho = build_evaluation_facts(laos_evaluation, "district_health_officer")["outbreak_detection"]
    assert "sensitivity_percent" not in dho and "specificity_percent" not in dho
