"""The signal facts: the level explained, the margin, percentages, caveats and privacy, per audience."""

import json

import pytest

from chap_llm.contracts.audience import AUDIENCES
from chap_llm.contracts.signal import CSumRule, PercentileRule, SeasonalRule
from chap_llm.facts import signal
from chap_llm.facts.caveats import CODE_ONLY_KEY
from chap_llm.facts.signal import build_signal_facts, classify_margin, percents
from tests.factories_signal import CASES, make_level, make_signal

EPI, DHO, DM = "epidemiologist", "district_health_officer", "decision_maker"
SEASONAL = SeasonalRule(std_multiplier=2.0)
ALL_YEARS = PercentileRule(quantile=0.75)


def facts_of(*levels, audience=EPI, **changes):
    return build_signal_facts(make_signal(*levels, **changes), audience)


# ── the whole dict ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_facts_for_one_level(audience):
    percentile = {"percentile": 75} if audience == EPI else {}
    assert build_signal_facts(CASES["just a signal"], audience) == {
        "result_type": "signal",
        "audience": audience,
        "model": {"name": "chapkit_simple_multistep_model", "version": None},
        "forecast": {"location": "Bokeo", "period": "2010-08", "horizon": 2},
        "signal": {"raised": True, "level": None},
        "chance": {"level": None, "percent": 53, "needed_percent": 50, "margin": "just_reached"},
        "threshold_rule": {
            "strategy": "percentile", **percentile, "baseline_years_requested": 5, "baseline_years_used": 5,
        },
        "caveats": ["signal_not_outbreak", "near_limit", "backtest_signal", "default_policy", "thresholds_unvalidated"],
        "caveats_code_only": [],
    }


def test_only_the_epidemiologist_gets_every_level():
    case = CASES["two levels, lower reached"]
    assert build_signal_facts(case, EPI)["levels"] == [
        {"name": "monitor", "reached": True, "percent": 81, "needed_percent": 50, "margin": "clearly_reached"},
        {"name": "action", "reached": False, "percent": 35, "needed_percent": 50, "margin": "clearly_below"},
    ]
    assert "levels" not in build_signal_facts(case, DHO)
    assert "levels" not in build_signal_facts(case, DM)


def test_nothing_judged_is_not_the_same_as_no_signal():
    facts = build_signal_facts(CASES["no threshold"], EPI)
    assert facts["signal"] == {"raised": None, "level": None}
    assert facts["chance"] is None
    assert facts["threshold_rule"]["baseline_years_used"] == 0
    assert facts["caveats"] == ["not_judged", "backtest_signal", "default_policy"]


@pytest.mark.parametrize("audience", AUDIENCES)
def test_with_several_levels_and_none_judged_no_level_gives_the_rule(audience):
    """The levels may have different rules, so the first one's would be told as the policy's."""
    facts = facts_of(make_level("monitor", None), make_level("action", None, rule=SEASONAL), audience=audience)
    assert facts["threshold_rule"] is None
    assert facts["caveats"] == ["not_judged", "backtest_signal", "default_policy"]


# ── privacy ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("audience", AUDIENCES)
@pytest.mark.parametrize("name", CASES)
def test_the_threshold_is_never_in_the_facts(name, audience):
    def facts_with(threshold):
        levels = [
            level if level.threshold is None else level.model_copy(update={"threshold": threshold})
            for level in CASES[name].levels
        ]
        return build_signal_facts(CASES[name].model_copy(update={"levels": levels}), audience)

    facts = facts_with(7351.25)
    assert "7351" not in json.dumps(facts)
    # stronger: another threshold changes nothing, so nothing derived from it is there either
    assert facts == facts_with(12.0)


@pytest.mark.parametrize("threshold,codes", [(0.0, ["zero_threshold"]), (-1.5, ["zero_threshold"]), (0.5, ["zero_threshold"]), (1.0, [])])
def test_a_threshold_of_zero_is_told_to_the_reader_only(threshold, codes):
    facts = facts_of(make_level(threshold=threshold))
    assert facts[CODE_ONLY_KEY] == codes
    assert facts["caveats"] == facts_of(make_level())["caveats"]


def test_zero_threshold_is_about_the_level_in_chance_only():
    facts = facts_of(make_level("monitor", 0.9, threshold=0.0), make_level("action", 0.8))
    assert facts["signal"]["level"] == "action" and facts[CODE_ONLY_KEY] == []


# ── which level the chance is about ───────────────────────────────────────────


@pytest.mark.parametrize("name,level,percent", [
    ("two levels, both reached", "action", 66),    # the most severe one reached
    ("only the severe level", "action", 40),
])
def test_the_chance_is_about_the_level_the_signal_carries(name, level, percent):
    facts = build_signal_facts(CASES[name], DM)
    assert facts["signal"] == {"raised": True, "level": level}
    assert (facts["chance"]["level"], facts["chance"]["percent"]) == (level, percent)


@pytest.mark.parametrize("audience", AUDIENCES)
@pytest.mark.parametrize("monitor,action,level", [
    ((0.3, 0.5), (0.7, 0.8), "action"),    # the severe level is closest
    ((0.4, 0.5), (0.3, 0.8), "monitor"),    # the mild level is closest
    ((0.5, 0.6), (0.4, 0.5), "monitor"),    # equally close, also with float noise: the least severe
    ((None, 0.5), (0.1, 0.5), "action"),   # a level without a threshold is not judged
    ((0.42, 0.5), (0.0, 0.05), "monitor"),    # just missed, though the other misses fewer points
    ((0.0, 0.05), (0.42, 0.5), "action"),
])
def test_without_a_signal_the_chance_is_about_the_closest_judged_level(monitor, action, level, audience):
    facts = facts_of(
        make_level("monitor", monitor[0], needed=monitor[1], used=4),
        make_level("action", action[0], needed=action[1], used=5),
        audience=audience,
    )
    assert facts["signal"] == {"raised": False, "level": None}
    assert facts["chance"]["level"] == level
    assert facts["threshold_rule"]["baseline_years_used"] == {"monitor": 4, "action": 5}[level]


@pytest.mark.parametrize("audience", AUDIENCES)
def test_a_close_miss_is_not_hidden_by_a_level_with_fewer_points_missing(audience):
    """With 50 samples 12 points below 50% is "just"; 10 points below 94% is "clearly"."""
    facts = facts_of(
        make_level("monitor", 0.38), make_level("action", 0.84, needed=0.94), n_samples=50, audience=audience)
    assert (facts["chance"]["level"], facts["chance"]["margin"]) == ("monitor", "just_below")
    assert "near_limit" in facts["caveats"]


# ── the margin ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("chance,needed,n_samples,margin", [
    (0.5, 0.5, 100, "just_reached"),
    (0.59, 0.5, 100, "just_reached"),
    (0.6, 0.5, 100, "clearly_reached"),     # exactly 10 points; 0.6 - 0.5 < 0.1 in floats
    (0.41, 0.5, 100, "just_below"),
    (0.4, 0.5, 100, "clearly_below"),
    (0.8, 0.5, 10, "just_reached"),         # few samples: two standard errors are 32 points
    (0.9, 0.5, 10, "clearly_reached"),
    (0.75, 0.5, 16, "clearly_reached"),     # exactly two standard errors
    (0.25, 0.5, 16, "clearly_below"),
    (0.95, 1.0, 10, "just_below"),          # no standard error at 100% needed: 10 points
    (1.0, 0.95, 1000, "clearly_reached"),   # less than 10 points of room: all of it is "clearly"
    (0.99, 0.95, 1000, "just_reached"),
    (0.0, 0.05, 1000, "clearly_below"),
    (0.01, 0.05, 1000, "just_below"),
    (0.86, 0.95, 1000, "just_below"),       # the other side has room for 10 points
    (1.0, 0.95, 10, "just_reached"),        # but 10 samples cannot tell
    (1.0, 1.0, 1000, "just_reached"),       # equal is never "clearly above"
    (0.0, 0.0, 1000, "just_reached"),
])
def test_the_margin(chance, needed, n_samples, margin):
    assert classify_margin(chance, needed, n_samples) == margin


# ── percentages ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("chance,needed,shown", [
    (0.29, 0.5, (29, 50)),
    (0.625, 0.5, (63, 50)),
    (0.504, 0.5, (50, 50)),                 # reached: 50 and 50 hides nothing
    (50 / 101, 0.5, (49.5, 50)),
    (0.4996, 0.5, (49.96, 50)),             # one decimal would still say 50
    (0.33, 0.333, (33, 33.3)),
    (0.996, 0.5, (99.6, 50)), (0.004, 0.5, (0.4, 50)),  # not all, and not none, of 1000 samples
    (0.0, 0.5, (0, 50)), (1.0, 0.5, (100, 50)),
])
def test_percentages_are_whole_unless_that_hides_a_missed_limit(chance, needed, shown):
    assert percents(chance, needed) == shown


def test_whole_percentages_have_no_decimal_point_in_the_json():
    assert '"percent": 72, "needed_percent": 50' in json.dumps(build_signal_facts(CASES["clear signal"], DM))


# ── the threshold rule ────────────────────────────────────────────────────────


@pytest.mark.parametrize("rule,number,requested", [
    (PercentileRule(quantile=0.975), {"percentile": 97.5}, None),
    (SEASONAL, {"std_multiplier": 2.0}, None),
    (CSumRule(std_multiplier=1.5, baseline_years_requested=5), {"std_multiplier": 1.5}, 5),
])
def test_the_threshold_rule_per_strategy(rule, number, requested):
    years = {"baseline_years_requested": requested, "baseline_years_used": 5}
    assert facts_of(make_level(rule=rule))["threshold_rule"] == {"strategy": rule.strategy, **number, **years}
    assert facts_of(make_level(rule=rule), audience=DM)["threshold_rule"] == {"strategy": rule.strategy, **years}


# ── caveats ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("level,short", [
    (make_level(requested=5, used=4), True),
    (make_level(requested=3, used=3), False),    # what was asked for, so not short
    (make_level(rule=SEASONAL, used=4), True),
    (make_level(rule=SEASONAL, used=5), False),
    (make_level(rule=ALL_YEARS, used=4), True),
])
def test_short_baseline(level, short):
    assert ("short_baseline" in facts_of(level)["caveats"]) == short


@pytest.mark.parametrize("period,requested,used,short", [
    ("2010-01", 5, 4, False), ("2010-12", 5, 4, False),    # chap-core can use no more than 4 of 5
    ("2010-01", 5, 3, True), ("2010-12", 5, 3, True),
    ("2010-02", 5, 4, True), ("2010-11", 5, 4, True),
    ("2010-01", None, 4, False), ("2010-01", None, 3, True), ("2010-02", None, 4, True),
    ("2010-W01", 5, 4, False), ("2010-W52", 5, 4, False), ("2010-W02", 5, 4, True), ("2010-W12", 5, 4, True),
    ("2010-S01", 5, 4, False), ("2010-S52", 5, 4, False), ("2010-S01", 5, 3, True), ("2010-S12", 5, 4, True),
])
def test_with_c_sum_one_year_less_is_complete_at_the_turn_of_the_year(period, requested, used, short):
    level = make_level(rule=CSumRule(std_multiplier=1.96, baseline_years_requested=requested), used=used)
    assert ("short_baseline" in facts_of(level, period=period, last_data_period=None)["caveats"]) == short


@pytest.mark.parametrize("rule", [PercentileRule(quantile=0.75, baseline_years_requested=5), SEASONAL])
def test_other_rules_can_use_every_year_in_january(rule):
    facts = facts_of(make_level(rule=rule, used=4), period="2010-01", last_data_period=None)
    assert "short_baseline" in facts["caveats"]


def test_near_limit_and_short_baseline_are_about_the_level_in_chance_only():
    facts = facts_of(make_level("monitor", 0.95), make_level("action", 0.45, used=2))
    assert not {"near_limit", "short_baseline"} & set(facts["caveats"])


@pytest.mark.parametrize("chance,first", [(0.9, "signal_not_outbreak"), (0.1, "no_signal_not_safe")])
def test_a_level_without_a_threshold_next_to_a_judged_one(chance, first):
    facts = facts_of(make_level("monitor", chance), make_level("action", None))
    assert facts["caveats"][0] == first
    assert "level_not_judged" in facts["caveats"] and "not_judged" not in facts["caveats"]
    assert facts["levels"][1] == {
        "name": "action", "reached": None, "percent": None, "needed_percent": 50, "margin": None,
    }


def test_a_live_signal_from_the_countrys_own_policy_with_validated_limits(monkeypatch):
    monkeypatch.setattr(signal.t, "THRESHOLDS_VALIDATED", True)
    assert facts_of(source="live", policy_source="chap")["caveats"] == ["signal_not_outbreak"]
