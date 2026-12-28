"""The signal contract: chap-core's rule for a signal, and what the contract rejects."""

import pytest
from pydantic import ValidationError

from chap_llm.contracts.signal import CSumRule, LevelResult, PercentileRule, SeasonalRule, SignalResult
from tests.factories_signal import CASES, make_level, make_signal

RAISED = {
    "clear signal": "signal", "just a signal": "signal", "exactly at the limit": "signal",
    "just no signal": None, "rounds up to the limit": None, "clearly no signal": None,
    "short history": "signal", "threshold is zero": "signal",
    "two levels, lower reached": "monitor", "two levels, both reached": "action", "only the severe level": "action",
}


@pytest.mark.parametrize("name", sorted(set(CASES) - {"no threshold"}))
def test_the_signal_carries_the_last_level_reached(name):
    result = CASES[name]
    level = result.level_reached
    assert (level and level.name) == RAISED[name]
    assert result.raised is (RAISED[name] is not None)


def test_a_forecast_that_could_not_be_judged_is_not_no_signal():
    result = CASES["no threshold"]
    assert result.raised is None and result.level_reached is None


def test_one_level_without_a_threshold_does_not_hide_the_other():
    assert make_signal(make_level("monitor", 0.9), make_level("action", None)).level_reached.name == "monitor"
    assert make_signal(make_level("monitor", 0.1), make_level("action", None)).raised is False


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_case_survives_json(name):
    assert SignalResult.model_validate_json(CASES[name].model_dump_json()) == CASES[name]


@pytest.mark.parametrize("rule", [
    PercentileRule(quantile=0.75), SeasonalRule(std_multiplier=2.0), CSumRule(std_multiplier=1.96, baseline_years_requested=5),
])
def test_all_three_chap_core_strategies_round_trip(rule):
    level = make_level(rule=rule)
    assert type(LevelResult.model_validate_json(level.model_dump_json()).rule) is type(rule)


def test_the_strategies_are_the_ones_chap_core_has():
    from chap_core.assessment.thresholds import get_threshold_strategies_registry

    ours = {rule.model_fields["strategy"].default for rule in (PercentileRule, SeasonalRule, CSumRule)}
    assert ours == set(get_threshold_strategies_registry())


@pytest.mark.parametrize("change, message", [
    ({"chance": None}, "must both be given"),
    ({"threshold": None}, "must both be given"),
    ({"baseline_years_used": 0}, "no past years"),
    ({"baseline_years_used": 6}, "more than the 5 requested"),
    ({"chance": 1.2}, "less than or equal to 1"),
    ({"chance": float("nan")}, "finite number"),
    ({"threshold": float("inf")}, "finite number"),
    ({"name": " "}, "at least 1 character"),
    ({"rule": {"strategy": "cusum"}}, "does not match any of the expected tags"),
])
def test_a_bad_level_is_rejected(change, message):
    with pytest.raises(ValidationError, match=message):
        LevelResult.model_validate(make_level().model_dump() | change)


@pytest.mark.parametrize("change, message", [
    ({"levels": []}, "at least 1 item"),
    ({"levels": [make_level("a"), make_level("a")]}, "its own name"),
    ({"period": "201008"}, "match pattern"),
    ({"period": "2010-13"}, "match pattern"),
    ({"period": "2024-W53"}, "2024 has no week 53"),
    ({"period": "2024-W00"}, "2024 has no week 0"),
    ({"last_data_period": "2010-08"}, "must end before"),
    ({"last_data_period": "2010-07"}, "must end before"),  # the forecast starts in 2010-07 (horizon 2)
    ({"last_data_period": "2010-W20"}, "different calendars"),
    ({"period": "2024-W03", "last_data_period": "2023-S50"}, "different calendars"),
    ({"horizon": 0}, "greater than or equal to 1"),
    ({"location": ""}, "at least 1 character"),
    ({"observed_cases": 12}, "Extra inputs are not permitted"),
])
def test_a_bad_result_is_rejected(change, message):
    with pytest.raises(ValidationError, match=message):
        make_signal(**change)


@pytest.mark.parametrize("last_data_period, period, horizon", [
    ("2009-12", "2010-01", 1),
    ("2010-03", "2010-08", 2),     # the last reports before the forecast are missing
    ("2023-W52", "2024-W03", 3),
])
def test_the_data_may_end_right_before_the_forecast_or_earlier(last_data_period, period, horizon):
    make_signal(last_data_period=last_data_period, period=period, horizon=horizon)
    if last_data_period != "2010-03":
        with pytest.raises(ValidationError, match="must end before"):
            make_signal(last_data_period=last_data_period, period=period, horizon=horizon + 1)


@pytest.mark.parametrize("calendar", ["W", "S"])
def test_the_weeks_are_the_ones_chap_core_has(calendar):
    from chap_core.exceptions import InvalidDateError
    from chap_core.time_period import TimePeriod

    def in_chap_core(period):
        try:
            return TimePeriod.parse(period) is not None
        except InvalidDateError:
            return False

    def in_contract(**periods):
        try:
            return bool(make_signal(**periods))
        except ValidationError:
            return False

    for year in range(2000, 2031):
        week_53 = f"{year}-{calendar}53"
        assert in_contract(period=week_53, last_data_period=None) == in_chap_core(week_53), week_53
        ends = dict(last_data_period=week_53 if in_chap_core(week_53) else f"{year}-{calendar}52", period=f"{year + 1}-{calendar}01")
        assert in_contract(**ends, horizon=1) and not in_contract(**ends, horizon=2), ends
