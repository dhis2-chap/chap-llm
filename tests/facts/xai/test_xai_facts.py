"""The XAI facts: main drivers, the surrogate fit, plain names and caveats, per audience."""

import json
import re

import pytest

from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts import xai
from chap_llm.facts.caveats import Caveat, build_caveats
from chap_llm.facts.xai import build_xai_facts, classify_surrogate_fit, input_words
from chap_llm.facts.xai.caveats import CAVEAT_TEXTS
from tests.factories_xai import make_lime_result, make_run, spans

EPI, DHO, DM = "epidemiologist", "district_health_officer", "decision_maker"


def result_of(*seed_weights, r2=0.95, **kw):
    """A result with one run per weights list, seeds 0, 1, ..."""
    runs = [make_run(seed, weights, r2=r2) for seed, weights in enumerate(seed_weights)]
    return make_lime_result(runs=runs, **kw)


# ── the two real examples ─────────────────────────────────────────────────────


def test_minimalist_for_the_epidemiologist():
    assert build_xai_facts(make_lime_result("minimalist"), EPI) == {
        "result_type": "xai",
        "audience": EPI,
        "model": {"name": "minimalist_example_uv", "version": None},
        "forecast": {"location": "Bokeo", "horizon": 1},
        "n_seeds": 5,
        "main_drivers": [
            {"name": "temperature", "direction": "down", "declared_by_model": None},
            {"name": "rainfall", "direction": "down", "declared_by_model": None},
        ],
        "n_unreliable_inputs": 2,
        "n_unreliable": 11,
        "unreliable_features": [
            "cases in 2012-04 to 2012-12",
            "cases in 2012-01 to 2012-03",
            "cases in 2011-10 to 2011-12",
            "cases in 2011-07 to 2011-09",
            "cases in 2011-04 to 2011-06",
            "cases in 2011-01 to 2011-03",
            "cases in 2010-10 to 2010-12",
            "cases in 2010-07 to 2010-09",
            "cases in 2010-04 to 2010-06",
            "cases in 2010-01 to 2010-03",
            "population",
        ],
        "surrogate_fit": {"status": "good", "r2": 0.95},
        "caveats": ["single_forecast", "not_causal", "thresholds_unvalidated", "unreliable_inputs"],
    }


def test_multistep_for_the_epidemiologist():
    """Recent cases come first: their mean |coefficient| (0.42) is just above rainfall's (0.40)."""
    assert build_xai_facts(make_lime_result("multistep"), EPI) == {
        "result_type": "xai",
        "audience": EPI,
        "model": {"name": "chapkit_simple_multistep_model", "version": None},
        "forecast": {"location": "Bokeo", "horizon": 1},
        "n_seeds": 5,
        "main_drivers": [
            {"name": "cases in 2009-04 to 2010-12", "direction": "up", "declared_by_model": None},
            {"name": "rainfall", "direction": "down", "declared_by_model": None},
            {"name": "temperature", "direction": "down", "declared_by_model": None},
        ],
        "n_unreliable_inputs": 2,
        "n_unreliable": 11,
        "unreliable_features": [
            "cases in 2008-01 to 2009-03",
            "cases in 2006-10 to 2007-12",
            "cases in 2005-07 to 2006-09",
            "cases in 2004-04 to 2005-06",
            "cases in 2003-01 to 2004-03",
            "cases in 2001-10 to 2002-12",
            "cases in 2000-07 to 2001-09",
            "cases in 1999-04 to 2000-06",
            "cases in 1998-01 to 1999-03",
            "humidity",
            "population",
        ],
        "surrogate_fit": {"status": "weak", "r2": 0.17},
        "caveats": ["single_forecast", "not_causal", "thresholds_unvalidated", "unreliable_inputs", "weak_surrogate_fit"],
    }


@pytest.mark.parametrize("audience", [DHO, DM])
@pytest.mark.parametrize("example,drivers,fit", [
    ("minimalist", [("temperature", "down"), ("rainfall", "down")], "good"),
    ("multistep", [("cases in 2009-04 to 2010-12", "up"), ("rainfall", "down"), ("temperature", "down")], "weak"),
])
def test_the_other_audiences_get_drivers_and_fit_status_only(audience, example, drivers, fit):
    facts = build_xai_facts(make_lime_result(example), audience)
    assert [(d["name"], d["direction"]) for d in facts["main_drivers"]] == drivers
    assert facts["surrogate_fit"] == {"status": fit}
    assert facts["n_unreliable_inputs"] == 2  # minimalist: cases, population; multistep: humidity, population
    assert "n_unreliable" not in facts and "unreliable_features" not in facts


# ── what each audience sees ───────────────────────────────────────────────────

ALL_KEYS = ["result_type", "audience", "model", "forecast", "n_seeds", "main_drivers", "n_unreliable_inputs", "surrogate_fit", "caveats"]


@pytest.mark.parametrize("audience,keys", [
    (EPI, ALL_KEYS[:7] + ["n_unreliable", "unreliable_features"] + ALL_KEYS[7:]),
    (DHO, ALL_KEYS),
    (DM, ALL_KEYS),
])
def test_keys_per_audience(audience, keys):
    facts = build_xai_facts(make_lime_result("multistep"), audience)
    assert list(facts) == keys
    assert ("r2" in facts["surrogate_fit"]) == (audience == EPI)


def test_an_unknown_audience_raises():
    with pytest.raises(ValueError):
        build_xai_facts(make_lime_result(), "journalist")


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_facts_are_json(audience):
    facts = build_xai_facts(make_lime_result("multistep"), audience)
    assert json.loads(json.dumps(facts)) == facts


# ── the LLM never sees raw feature names or coefficients ─────────────────────


def _values(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from _values(v)
    elif isinstance(value, list):
        for v in value:
            yield from _values(v)
    else:
        yield value


@pytest.mark.parametrize("example", ["minimalist", "multistep"])
@pytest.mark.parametrize("audience", AUDIENCES)
def test_no_raw_feature_names_or_coefficients(example, audience):
    result = make_lime_result(example)
    facts = build_xai_facts(result, audience)
    without_model = {k: v for k, v in facts.items() if k not in ("model", "caveats", "result_type", "audience")}
    strings = [v for v in _values(without_model) if isinstance(v, str)]
    assert not [s for s in strings if "_" in s], strings
    numbers = [v for v in _values(facts) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    expected = [result.horizon, len(result.runs), facts["n_unreliable_inputs"]]
    if audience == EPI:
        expected += [facts["surrogate_fit"]["r2"], facts["n_unreliable"]]
    assert sorted(numbers) == sorted(expected)
    text = json.dumps(facts)
    coefficients = {w.coefficient for run in result.runs for w in run.weights if w.coefficient != 0}
    assert not [c for c in coefficients if re.search(rf"(?<![\d.]){re.escape(str(abs(c)))}(?!\d)", text)]


# ── the main-driver rule ──────────────────────────────────────────────────────


def drivers(facts):
    return [(d["name"], d["direction"]) for d in facts["main_drivers"]]


# four small features: with one more, a result has the minimum of five features to judge
SMALL = [("population", 0.1), ("mean_relative_humidity", 0.1), ("disease_cases_lag_1", 0.1), ("disease_cases_lag_3", 0.1)]


def test_a_large_feature_with_the_same_sign_in_every_seed_is_a_main_driver():
    seeds = [[("rainfall", c), *SMALL] for c in (-1.0, -0.8, -0.9)]
    facts = build_xai_facts(result_of(*seeds), EPI)
    assert drivers(facts) == [("rainfall", "down")]
    assert facts["n_unreliable"] == 4


def test_a_sign_flip_breaks_agreement():
    facts = build_xai_facts(result_of([("rainfall", -1.0), *SMALL], [("rainfall", 1.0), *SMALL], [("rainfall", -1.0), *SMALL]), EPI)
    assert drivers(facts) == []
    assert "no_main_driver" in facts["caveats"]


def test_a_zero_coefficient_breaks_agreement():
    facts = build_xai_facts(result_of([("rainfall", -2.0), *SMALL], [("rainfall", 0.0), *SMALL], [("rainfall", -2.0), *SMALL]), EPI)
    assert drivers(facts) == []


def test_a_steady_feature_with_a_small_share_is_not_a_main_driver():
    """Rainfall carries about 3% of the total weight; each small feature about 7%."""
    weights = [("rainfall", 0.05), ("mean_temperature", -1.0), *SMALL]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert drivers(facts) == [("temperature", "down")]
    assert facts["n_unreliable"] == 5


def test_a_direction_that_does_not_hold_over_the_seeds_is_not_a_main_driver():
    """Rainfall keeps its sign but its size jumps: the t-test does not show a direction."""
    seeds = [[("rainfall", c), ("mean_temperature", t_), *SMALL]
             for c, t_ in ((-0.01, -1.0), (-3.0, -1.1), (-0.02, -0.9))]
    facts = build_xai_facts(result_of(*seeds), EPI)
    assert drivers(facts) == [("temperature", "down")]
    assert "rainfall" in facts["unreliable_features"]


def test_drivers_are_listed_by_mean_size_largest_first():
    seed_weights = [("rainfall", -1.0), ("mean_temperature", 2.0), *SMALL]
    facts = build_xai_facts(result_of(seed_weights, seed_weights, seed_weights), EPI)
    assert drivers(facts) == [("temperature", "up"), ("rainfall", "down")]


def test_each_history_segment_is_judged_on_its_own_and_may_point_either_way():
    seed_weights = [("disease_cases_lag_0", 1.0), ("disease_cases_lag_2", -0.9), *SMALL[:2], ("rainfall", 0.05)]
    periods = {"disease_cases": spans([(0, "2010-07", "2010-12"), (2, "2009-07", "2009-12")])}
    facts = build_xai_facts(result_of(seed_weights, seed_weights, seed_weights, segment_periods=periods), EPI)
    assert drivers(facts) == [("cases in 2010-07 to 2010-12", "up"), ("cases in 2009-07 to 2009-12", "down")]


def test_the_share_can_be_patched(monkeypatch):
    """Temperature carries 13% of the weight in the multistep run: a share of 15% drops it."""
    monkeypatch.setattr(xai.t, "MAIN_DRIVER_SHARE", 0.15)
    facts = build_xai_facts(make_lime_result("multistep"), EPI)
    assert drivers(facts) == [("cases in 2009-04 to 2010-12", "up"), ("rainfall", "down")]
    assert facts["n_unreliable"] == 12


@pytest.mark.parametrize("scale", [1.0, 1e-13])
def test_a_feature_exactly_on_the_share_is_a_main_driver(scale):
    """Ten equal features carry exactly 10% each; with eleven, each is below. The float slack
    is relative, so very small coefficients are judged like large ones."""
    ten = [(f"x{i}", -scale) for i in range(10)]
    assert len(drivers(build_xai_facts(result_of(ten, ten, ten), EPI))) == 10
    eleven = [*ten, ("x10", -scale)]
    assert drivers(build_xai_facts(result_of(eleven, eleven, eleven), EPI)) == []
    assert "no_main_driver" in codes(result_of(eleven, eleven, eleven))


# ── the surrogate fit ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("r2,status", [(0.49, "weak"), (0.5, "good"), (-0.3, "weak"), (1.0, "good")])
def test_classify_surrogate_fit(r2, status):
    assert classify_surrogate_fit(r2) == status


def test_the_fit_uses_the_median_r2_rounded():
    runs = [make_run(seed, r2=r2) for seed, r2 in enumerate([0.1, 0.499, 0.9])]
    facts = build_xai_facts(make_lime_result(runs=runs), EPI)
    assert facts["surrogate_fit"] == {"status": "good", "r2": 0.5}


def test_the_weak_fit_cut_off_can_be_patched(monkeypatch):
    monkeypatch.setattr(xai.t, "WEAK_FIT_R2", 0.1)
    facts = build_xai_facts(make_lime_result("multistep"), EPI)
    assert facts["surrogate_fit"] == {"status": "good", "r2": 0.17}
    assert "weak_surrogate_fit" not in facts["caveats"]


# ── plain names ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("column,words", [
    ("disease_cases", "cases"),
    ("rainfall", "rainfall"),
    ("mean_temperature", "temperature"),
    ("mean_relative_humidity", "humidity"),
    ("population", "population"),
    ("soil_moisture", "soil moisture"),
    ("ndvi", "ndvi"),
])
def test_input_words(column, words):
    assert input_words(column) == words


def test_an_unknown_input_falls_back_to_its_column_name_in_words():
    weights = [("soil_moisture", 1.0), *SMALL]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert drivers(facts) == [("soil moisture", "up")]


def test_a_future_step_names_its_forecast_period():
    seed_weights = [("rainfall_fut_2", 1.0), ("rainfall_fut_1", 0.1), *SMALL]
    facts = build_xai_facts(result_of(seed_weights, seed_weights, seed_weights, horizon=3), EPI)
    assert drivers(facts) == [("rainfall in forecast period 2", "up")]
    assert "rainfall in forecast period 1" in facts["unreliable_features"]


def test_without_segment_periods_a_segment_is_named_by_its_place_in_time():
    facts = build_xai_facts(make_lime_result("multistep", segment_periods=None), EPI)
    assert drivers(facts)[0] == ("cases, most recent period", "up")
    older = [f"cases, {n} most recent period" for n in ("2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th")]
    assert facts["unreliable_features"] == [*older, "humidity", "population"]
    assert facts["n_unreliable"] == 11


def test_a_segment_of_one_period_names_it_once():
    periods = {"disease_cases": spans([(0, "2012-04", "2012-04")])}
    weights = [("disease_cases_lag_0", 1.0), *SMALL[:2], ("rainfall", 0.1), ("mean_temperature", 0.1)]
    facts = build_xai_facts(result_of(weights, weights, weights, segment_periods=periods), EPI)
    assert drivers(facts) == [("cases in 2012-04", "up")]


# ── caveats ───────────────────────────────────────────────────────────────────


def codes(result):
    return build_xai_facts(result, EPI)["caveats"]


def test_no_thresholds_caveat_once_the_cut_offs_are_validated(monkeypatch):
    monkeypatch.setattr(xai.t, "THRESHOLDS_VALIDATED", True)
    weights = [("rainfall", -2.0), *SMALL]
    assert "thresholds_unvalidated" not in codes(result_of(weights, weights, weights))


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_thresholds_caveat_has_a_sentence(audience):
    assert CAVEAT_TEXTS["thresholds_unvalidated"][audience]


def test_single_forecast_and_not_causal_always_come_first():
    assert codes(make_lime_result())[:2] == ["single_forecast", "not_causal"]


def test_equal_large_features_are_all_main_drivers():
    """Finding 1 of the sixth review: three equal features are never split by name."""
    weights = [("rainfall", -1.0), ("mean_temperature", -1.0), ("population", -1.0),
               ("mean_relative_humidity", 0.1), ("disease_cases_lag_1", 0.1)]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert sorted(drivers(facts)) == [("population", "down"), ("rainfall", "down"), ("temperature", "down")]


def test_the_other_audiences_get_the_unreliable_caveat_only_for_a_whole_input():
    """Only older case periods are not reliable: every data input has a main-driver part."""
    lags = [(f"disease_cases_lag_{k}", 0.01) for k in range(1, 4)]
    seed_1 = [("disease_cases_lag_0", 1.0), ("rainfall", -1.0), ("mean_temperature", -1.0), *lags]
    seed_2 = [("disease_cases_lag_0", 1.0), ("rainfall", -1.0), ("mean_temperature", -1.0),
              *[(name, -c) for name, c in lags]]
    result = result_of(seed_1, seed_2, seed_1)
    assert "unreliable_inputs" in build_xai_facts(result, EPI)["caveats"]
    for audience in (DHO, DM):
        facts = build_xai_facts(result, audience)
        assert facts["n_unreliable_inputs"] == 0
        assert "unreliable_inputs" not in facts["caveats"]


def test_no_main_driver():
    result = result_of([("rainfall", -1.0), *SMALL], [("rainfall", 1.0), *SMALL], [("rainfall", -1.0), *SMALL])
    assert codes(result) == ["single_forecast", "not_causal", "thresholds_unvalidated", "unreliable_inputs", "no_main_driver"]


def test_weak_surrogate_fit():
    assert "weak_surrogate_fit" in codes(result_of([("rainfall", -1.0), *SMALL], r2=0.3))
    assert "weak_surrogate_fit" not in codes(result_of([("rainfall", -1.0), *SMALL], r2=0.8))


def test_unused_inputs_weighted_when_a_main_driver_is_not_declared():
    result = make_lime_result("minimalist", features_used_by_model=["rainfall"])
    assert codes(result)[-1] == "unused_inputs_weighted"


def test_small_weight_on_an_undeclared_input_is_normal():
    """The minimalist model uses rainfall and temperature only; the case segments get small weight."""
    result = make_lime_result("minimalist", features_used_by_model=["rainfall", "mean_temperature"])
    assert "unused_inputs_weighted" not in codes(result)


def test_no_unused_inputs_caveat_when_the_model_does_not_declare_its_inputs():
    assert "unused_inputs_weighted" not in codes(make_lime_result("minimalist"))


def test_the_codes_with_a_sentence_are_the_codes_the_facts_layer_can_emit():
    emitted = set(codes(make_lime_result("multistep", features_used_by_model=["rainfall"])))
    emitted |= set(codes(result_of([("rainfall", -1.0), *SMALL], [("rainfall", 1.0), *SMALL], [("rainfall", -1.0), *SMALL])))
    emitted |= set(codes(result_of([("rainfall", -1.0), *SMALL])))  # one run
    emitted |= set(codes(result_of([("rainfall", -1.0), *SMALL], [("rainfall", -1.0), *SMALL])))  # two runs
    emitted |= set(codes(make_lime_result("minimalist", features_used_by_model=["rainfall", "soil_moisture"])))
    emitted |= set(codes(result_of(*[[("rainfall", -1.0), ("population", 0.1)]] * 3)))
    assert emitted == set(CAVEAT_TEXTS)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_build_caveats_writes_the_xai_sentences(audience):
    facts = build_xai_facts(make_lime_result("multistep"), audience)
    caveats = build_caveats(facts["caveats"], audience, facts, result_type="xai")
    assert caveats == [Caveat(code=code, text=CAVEAT_TEXTS[code][audience]) for code in facts["caveats"]]


# ── review fixes (PR 21) ──────────────────────────────────────────────────────


def test_one_run_gets_the_single_run_caveat():
    assert "single_run" in codes(result_of([("rainfall", -1.0), *SMALL]))
    assert "single_run" not in codes(result_of([("rainfall", -1.0), *SMALL], [("rainfall", -1.0), *SMALL]))


def test_features_without_weight_do_not_count_towards_the_minimum():
    """Padding with zeros never makes a result judgeable: rainfall alone is too few."""
    zeros = [(name, 0.0) for name, _ in SMALL]
    weights = [("rainfall", -5.0), *zeros]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert facts["main_drivers"] is None
    assert "too_few_features" in facts["caveats"]
    four = [("rainfall", -5.0), *SMALL[:3]]
    padded = [*four, ("soil_moisture", 0.0)]
    assert build_xai_facts(result_of(padded, padded, padded), EPI)["main_drivers"] is None


def test_a_feature_among_features_without_weight_is_a_main_driver():
    """Five features with weight are enough; zeros next to them change nothing."""
    weights = [("rainfall", -5.0), *SMALL, ("soil_moisture", 0.0)]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert drivers(facts) == [("rainfall", "down")]


def test_each_driver_says_whether_the_model_declares_its_input():
    facts = build_xai_facts(make_lime_result("minimalist", features_used_by_model=["rainfall"]), EPI)
    assert [(d["name"], d["declared_by_model"]) for d in facts["main_drivers"]] == [
        ("temperature", False), ("rainfall", True),
    ]
    facts = build_xai_facts(make_lime_result("minimalist"), EPI)
    assert {d["declared_by_model"] for d in facts["main_drivers"]} == {None}


def test_two_inputs_with_the_same_plain_words_keep_their_column_words():
    weights = [("mean_temperature", 2.0), ("temperature", -2.0), *SMALL]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert drivers(facts) == [("mean temperature", "up"), ("temperature", "down")]


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_weak_fit_sentence_does_not_claim_main_drivers(audience):
    """It can come together with no_main_driver."""
    assert "main driver" not in CAVEAT_TEXTS["weak_surrogate_fit"][audience]


# ── second review (PR 21) ─────────────────────────────────────────────────────


def test_large_features_do_not_raise_their_own_bar():
    """Two of six features carry nearly all the weight; the small ones are about 2% each."""
    weights = [("rainfall", -3.3), ("mean_temperature", -2.6), ("population", 0.15), ("mean_relative_humidity", 0.1),
               ("disease_cases_lag_1", 0.12), ("disease_cases_lag_3", 0.11)]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert drivers(facts) == [("rainfall", "down"), ("temperature", "down")]


def test_one_large_feature_next_to_tiny_ones_is_a_main_driver():
    weights = [("rainfall", -5.0), *[(name, 0.0001) for name, _ in SMALL]]
    assert drivers(build_xai_facts(result_of(weights, weights, weights), EPI)) == [("rainfall", "down")]


def test_a_declared_input_the_explanation_did_not_weigh_gets_a_caveat():
    result = make_lime_result("minimalist", features_used_by_model=["rainfall", "mean_temperature", "soil_moisture"])
    assert "declared_inputs_not_explained" in codes(result)
    result = make_lime_result("minimalist", features_used_by_model=["rainfall", "mean_temperature"])
    assert "declared_inputs_not_explained" not in codes(result)


def test_n_unreliable_counts_the_listed_names():
    facts = build_xai_facts(make_lime_result("minimalist"), EPI)
    assert facts["n_unreliable"] == len(facts["unreliable_features"])


@pytest.mark.parametrize("audience", AUDIENCES)
def test_n_unreliable_inputs_counts_data_inputs_without_any_main_driver_part(audience):
    """Minimalist: 10 case periods and population are not reliable, so 2 data inputs.
    Multistep: recent cases are a main driver, so cases does not count; humidity and population do."""
    assert build_xai_facts(make_lime_result("minimalist"), audience)["n_unreliable_inputs"] == 2
    assert build_xai_facts(make_lime_result("multistep"), audience)["n_unreliable_inputs"] == 2


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_unreliable_inputs_sentence_assumes_no_driver_and_no_second_run(audience):
    """It also comes with no_main_driver and with single_run."""
    text = CAVEAT_TEXTS["unreliable_inputs"][audience]
    assert "other inputs" not in text and "remaining" not in text and "between runs" not in text


def test_column_words_that_still_collide_are_numbered_without_underscores():
    weights = [("soil_moisture", 2.0), ("soil__moisture", -2.0), *SMALL]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert drivers(facts) == [("soil moisture", "down"), ("soil moisture (2)", "up")]


def test_history_segments_come_before_forecast_periods():
    weights = [("rainfall_lag_0", 0.1), ("rainfall_lag_1", 0.1), ("rainfall_fut_1", 0.1), ("rainfall_fut_2", 0.1),
               ("population", 0.1), ("mean_temperature", -2.0)]
    periods = {"rainfall": spans([(0, "2010-07", "2010-12"), (1, "2010-01", "2010-06")])}
    facts = build_xai_facts(result_of(weights, weights, weights, horizon=2, segment_periods=periods), EPI)
    assert facts["unreliable_features"] == [
        "population", "rainfall in 2010-07 to 2010-12", "rainfall in 2010-01 to 2010-06",
        "rainfall in forecast period 1", "rainfall in forecast period 2",
    ]


def test_a_feature_summary_can_be_hashed():
    summaries = xai.summarize_features(make_lime_result("minimalist"))
    assert len(set(summaries)) == len(summaries)


# ── the main-driver rule: edge cases ─────────────────────────────────────────
# Each case: the mean |coefficient| per feature (the same in both seeds, one sign) and the
# main drivers expected. The rule: at least 10% of the total weight, a direction that holds
# over the seeds, and at least 5 features. The properties R1-R8 are in
# test_main_driver_properties.py.

EDGE_CASES = {
    "four_features_are_too_few": ([5.0, 0.1, 0.1, 0.1], []),
    "five_features_are_enough": ([5.0, 0.1, 0.1, 0.1, 0.1], [0]),
    # features that are 0 do not count towards the minimum of 5
    "tiny_next_to_zeros": ([5.0, 0.001, 0.0, 0.0, 0.0], []),
    "a_large_one_among_zeros": ([5.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.1], [0]),
    "two_large_of_six": ([3.3, 2.6, 0.15, 0.1, 0.12, 0.11], [0, 1]),
    "three_large_of_six": ([3.0, 2.8, 2.6, 0.1, 0.1, 0.1], [0, 1, 2]),
    "three_equal_large_of_five": ([1.0, 1.0, 1.0, 0.1, 0.1], [0, 1, 2]),
    # with few features, equal ones each carry a large share: all are named (a deliberate limit)
    "five_equal": ([1.0, 1.0, 1.0, 1.0, 1.0], [0, 1, 2, 3, 4]),
    "just_below_the_share": ([5.0, 3.0, 0.999, 0.001, 0.5, 0.5], [0, 1]),
    "exactly_on_the_share": ([5.0, 3.0, 1.0, 0.0, 0.5, 0.5], [0, 1, 2]),
    "all_zero": ([0.0, 0.0, 0.0, 0.0, 0.0], []),
    "seven_large_of_thirteen": ([1.3, 1.25, 1.2, 1.15, 1.1, 1.05, 1.0, 0.05, 0.04, 0.03, 0.02, 0.02, 0.02], list(range(7))),
    # many similar large features dilute each share: the smaller ones fall below 10% (a deliberate limit)
    "nine_large_of_thirteen": ([1.3, 1.25, 1.2, 1.15, 1.1, 1.07, 1.05, 1.04, 1.03, .03, .03, .03, .03], list(range(8))),
    "thirteen_equal": ([1.0] * 13, []),
    # the real Simple Multistep sizes (rounded): three drivers, then a smooth tail
    "multistep_like": ([.422, .401, .192, .08, .071, .06, .05, .045, .04, .035, .03, .025, .02], [0, 1, 2]),
}


@pytest.mark.parametrize("case", EDGE_CASES)
def test_main_driver_rule_edge_cases(case):
    sizes, expected = EDGE_CASES[case]
    names = [f"x{i}" for i in range(len(sizes))]
    weights = [(names[i], -size) for i, size in enumerate(sizes)]
    summaries = xai.summarize_features(result_of(weights, weights, weights))
    assert sorted(names.index(s.weight.input) for s in summaries if s.is_main_driver) == expected


def test_a_steady_feature_below_large_flipping_ones_is_not_a_main_driver():
    sizes = [5.0, 5.0, 5.0, 5.0, 0.1]
    seed_1 = [(f"x{i}", -size) for i, size in enumerate(sizes)]
    seed_2 = [(f"x{i}", size if i < 4 else -size) for i, size in enumerate(sizes)]
    assert not any(s.is_main_driver for s in xai.summarize_features(result_of(seed_1, seed_2)))


def test_too_few_features_replaces_the_judging_caveats():
    weights = [("rainfall", -5.0), ("population", 0.1)]
    assert codes(result_of(weights, weights, weights)) == ["single_forecast", "not_causal", "thresholds_unvalidated", "too_few_features"]


def test_a_declared_input_with_only_zero_weight_is_not_explained():
    weights = [("rainfall", -1.0), ("soil_moisture", 0.0), *SMALL]
    result = result_of(weights, weights, weights, features_used_by_model=["rainfall", "soil_moisture"])
    assert "declared_inputs_not_explained" in codes(result)


def test_a_small_negative_r2_is_never_minus_zero():
    runs = [make_run(seed, r2=-0.001) for seed in range(2)]
    r2 = build_xai_facts(make_lime_result(runs=runs), EPI)["surrogate_fit"]["r2"]
    assert r2 == 0.0 and str(r2) == "0.0"


def test_mean_temperature_keeps_its_qualifier_next_to_another_temperature():
    weights = [("mean_temperature", -2.0), ("max_temperature", 2.0), *SMALL]
    facts = build_xai_facts(result_of(weights, weights, weights), EPI)
    assert drivers(facts) == [("max temperature", "up"), ("mean temperature", "down")]


# ── fourth review (PR 21) ─────────────────────────────────────────────────────

def test_a_large_flipping_feature_still_counts_in_the_total():
    """Its direction is unknown, but it carries most of the weight: rainfall's share is too small."""
    flip = [("disease_cases_lag_3", 2.0)], [("disease_cases_lag_3", -2.0)]
    rest = [("rainfall", -0.15), ("population", 0.02), ("mean_relative_humidity", 0.02), ("disease_cases_lag_1", 0.02),
            ("mean_temperature", 0.02)]
    facts = build_xai_facts(result_of(flip[0] + rest, flip[1] + rest, flip[0] + rest), EPI)
    assert drivers(facts) == []
    assert "no_main_driver" in facts["caveats"]


@pytest.mark.parametrize("audience", AUDIENCES)
def test_with_too_few_features_nothing_is_called_not_reliable(audience):
    weights = [("rainfall", -5.0), ("population", 0.1)]
    facts = build_xai_facts(result_of(weights, weights, weights), audience)
    # None, not 0: nothing was judged (CLAUDE.md: never 0 for "missing")
    assert facts["main_drivers"] is None and facts["n_unreliable_inputs"] is None
    if audience == EPI:
        assert facts["n_unreliable"] is None and facts["unreliable_features"] is None


def test_the_unused_inputs_sentence_allows_several_drivers():
    assert CAVEAT_TEXTS["unused_inputs_weighted"][EPI].startswith("One or more main drivers")


# ── fifth review (PR 21) ──────────────────────────────────────────────────────


def test_a_name_clash_among_main_drivers_is_caught_for_every_audience():
    weights = [("rainfall_fut_1", 3.0), ("rainfall_in_forecast_period_1", 3.0), *SMALL]
    for audience in AUDIENCES:
        with pytest.raises(RuntimeError, match="share a plain name"):
            build_xai_facts(result_of(weights, weights, weights, horizon=2), audience)


@pytest.mark.parametrize("code", ["unused_inputs_weighted", "declared_inputs_not_explained"])
@pytest.mark.parametrize("audience", AUDIENCES)
def test_caveat_sentences_hold_for_one_or_several(code, audience):
    text = CAVEAT_TEXTS[code][audience]
    assert not text.startswith(("One of the", "Some ", "A main driver is")), text


def test_the_no_driver_sentence_covers_a_large_input_whose_direction_changes():
    assert "consistent in direction" in CAVEAT_TEXTS["no_main_driver"][DHO]
    assert "consistently" in CAVEAT_TEXTS["no_main_driver"][DM]


# ── sixth review (PR 21) ──────────────────────────────────────────────────────


@pytest.mark.parametrize("declared,expected", [
    (["rainfall", "mean_temperature", "disease_cases"], True),   # A: the model lists its case history
    (["rainfall", "mean_temperature"], None),                    # B: not listed: not known
    (None, None),                                                # C: the model lists no inputs
])
def test_whether_the_model_reads_its_case_history(declared, expected):
    """chap-core's template lists covariates only, so an unlisted target is "not known"."""
    result = make_lime_result("multistep", features_used_by_model=declared, target="disease_cases")
    facts = build_xai_facts(result, DHO)
    assert facts["main_drivers"][0]["declared_by_model"] is expected
    assert "unused_inputs_weighted" not in facts["caveats"]
    assert "declared_inputs_not_explained" not in facts["caveats"]


def test_a_declared_list_without_a_target_is_rejected():
    """Row D (seventh review): without the target the case history would be taken for an
    input the model does not use, a false caution. The contract asks for the target."""
    with pytest.raises(ValueError, match="features_used_by_model needs target too"):
        make_lime_result("multistep", features_used_by_model=["rainfall", "mean_temperature"], target=None)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_two_runs_are_too_few(audience):
    weights = [("rainfall", -1.0), *SMALL]
    facts = build_xai_facts(result_of(weights, weights), audience)
    assert facts["main_drivers"] is None
    assert facts["caveats"] == ["single_forecast", "not_causal", "thresholds_unvalidated", "too_few_runs"]


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_no_driver_sentence_is_about_the_explanation_not_the_model(audience):
    assert CAVEAT_TEXTS["no_main_driver"][audience].startswith("The explanation could not show")


def test_an_undeclared_covariate_driver_still_gets_the_caveat_with_a_target():
    result = make_lime_result("minimalist", features_used_by_model=["rainfall"], target="disease_cases")
    assert "unused_inputs_weighted" in codes(result)


def test_a_feature_summary_says_none_when_nothing_was_judged():
    """Not judged is not "not a main driver" (CLAUDE.md: Optional, never a falsy value)."""
    summaries = xai.summarize_features(result_of([("rainfall", -1.0), *SMALL]))
    assert {s.is_main_driver for s in summaries} == {None}


@pytest.mark.parametrize("audience", AUDIENCES)
def test_one_run_is_not_judged(audience):
    facts = build_xai_facts(result_of([("rainfall", -1.0), *SMALL]), audience)
    assert facts["main_drivers"] is None and facts["n_unreliable_inputs"] is None
    assert facts["caveats"] == ["single_forecast", "not_causal", "thresholds_unvalidated", "single_run"]


def test_a_tiny_feature_next_to_a_flipping_giant_is_not_a_main_driver():
    zeros = [("mean_relative_humidity", 0.0005), ("mean_temperature", 0.0005), ("disease_cases_lag_1", 0.0005)]
    seed_1 = [("rainfall", 5.0), ("population", -0.001), *zeros]
    seed_2 = [("rainfall", -5.0), ("population", -0.001), *zeros]
    for audience in AUDIENCES:
        assert build_xai_facts(result_of(seed_1, seed_2, seed_1), audience)["main_drivers"] == []


@pytest.mark.parametrize("audience", [EPI, DHO])
def test_the_unreliable_sentence_covers_small_and_unsteady_features(audience):
    text = CAVEAT_TEXTS["unreliable_inputs"][audience]
    assert "small" in text or "share" in text
    assert "consistent" in text or "direction" in text


# ── ninth review (PR 21) ──────────────────────────────────────────────────────


def test_one_run_never_names_a_driver_even_if_the_minimum_is_lowered(monkeypatch):
    """A single value cannot be tested, so the facts and the caveats never contradict."""
    monkeypatch.setattr(xai.t, "MIN_RUNS", 1)
    facts = build_xai_facts(result_of([("rainfall", -1.0), *SMALL]), EPI)
    assert facts["main_drivers"] == []
    assert "single_run" not in facts["caveats"] and "no_main_driver" in facts["caveats"]


def test_near_equal_coefficients_raise_no_warning():
    """The t-test is computed without scipy's precision warning (no catch_warnings needed)."""
    import warnings

    seeds = [[("rainfall", c), *SMALL] for c in (1.0, 1.0 + 1e-15, 1.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert drivers(build_xai_facts(result_of(*seeds), EPI)) == [("rainfall", "up")]


def test_evaluation_code_does_not_load_scipy_stats():
    import subprocess
    import sys

    code = ("import sys, chap_llm.facts.caveats, chap_llm.prompt.builder, chap_llm.check.checker; "
            "print('scipy.stats' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
