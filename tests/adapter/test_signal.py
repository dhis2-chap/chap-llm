"""Tests for the signal adapter: it must agree with chap-core's label_cells on every forecast
in the example files, and use nothing reported after the forecast was made."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from chap_core.assessment.evaluation import Evaluation
from chap_core.assessment.outbreak_metrics.scoring import label_cells
from chap_core.assessment.thresholds.params import CSumParams, PercentileParams, SeasonalParams
from chap_core.database.signal_tables import SignalLevel
from chap_core.time_period import TimePeriod

from chap_llm.adapter.signal import load_signal, load_signals

DATA = Path(__file__).parents[1] / "data"
MULTISTEP = "lao_simple_multistep_eval.nc"


def make_level(params, needed=0.5, name="signal"):
    return SignalLevel(name=name, output_code=name, threshold_params=params, alarm_threshold=needed)


def percentile(quantile=0.75, years=5):
    return PercentileParams(type="percentile", quantile=quantile, baseline_years=years)


def seasonal(k=1.0):
    return SeasonalParams(type="seasonal", std_multiplier=k)


def c_sum(years=5, k=1.0):
    return CSumParams(type="c_sum", std_multiplier=k, baseline_years=years)


DEFAULT = [make_level(percentile())]
TWO_LEVELS = [make_level(percentile(), 0.6, "monitor"), make_level(percentile(0.95), 0.3, "action")]


@cache
def read(path):
    """The reported cases and the forecasts in a file, with periods as in the contract."""
    flat = Evaluation.from_file(path).to_flat()
    cases = pd.concat([pd.DataFrame(flat.historical_observations), pd.DataFrame(flat.observations)])
    forecasts = pd.DataFrame(flat.forecasts)
    for table in (cases, forecasts):
        table["time_period"] = table["time_period"].map(lambda p: TimePeriod.parse(p).to_string())
    return cases[["location", "time_period", "disease_cases"]], forecasts


def reached_by_chap_core(cases, forecasts, levels):
    """{(location, period, horizon): [signal at each level]} for the cells label_cells keeps."""
    labelled = label_cells(cases, forecasts, levels).sort_values("level")
    cell = ["location", "time_period", "horizon_distance"]
    return {key: signals.tolist() for key, signals in labelled.groupby(cell)["signal"]}


# n_no_observation: cells label_cells drops because nothing was reported for the period forecast
@pytest.mark.parametrize("file, levels, n_cells, n_no_observation", [
    ("eval.nc", None, 6, 0),
    ("lao_naive_eval.nc", None, 1152, 6),
    ("lao_seasonal_median_eval.nc", None, 1152, 6),
    (MULTISTEP, None, 1152, 6),
    (MULTISTEP, TWO_LEVELS, 1152, 6),
    (MULTISTEP, [make_level(seasonal())], 1152, 6),
    (MULTISTEP, [make_level(c_sum())], 1152, 6),
])
def test_agrees_with_chap_core_on_every_cell(file, levels, n_cells, n_no_observation):
    results = {(r.location, r.period, r.horizon): r for r in load_signals(DATA / file, levels=levels)}
    cases, forecasts = read(DATA / file)
    levels = levels or DEFAULT
    expected = reached_by_chap_core(cases, forecasts, levels)

    observed = set(zip(cases["location"], cases["time_period"]))
    no_observation = {cell for cell in results if cell[:2] not in observed}
    assert (len(results), len(no_observation)) == (n_cells, n_no_observation)
    # label_cells also drops cells without a threshold: these files have none
    assert set(expected) == set(results) - no_observation

    # What is reported for the forecast period does not change the signal, only whether label_cells
    # keeps the cell. So make up a value, for one place and period at a time: a forecast for a
    # later period would count it as history.
    for location, period in {cell[:2] for cell in no_observation}:
        made_up = pd.DataFrame([{"location": location, "time_period": period, "disease_cases": 0.0}])
        one = forecasts[(forecasts["location"] == location) & (forecasts["time_period"] == period)]
        expected |= reached_by_chap_core(pd.concat([cases, made_up]), one, levels)

    assert {cell: [level.reached for level in r.levels] for cell, r in results.items()} == expected
    assert {cell: r.raised for cell, r in results.items()} == {cell: any(s) for cell, s in expected.items()}
    if n_cells > 6:
        assert {r.raised for r in results.values()} == {True, False}  # the test sees both answers


def test_one_forecast_and_its_metadata():
    result = load_signal(DATA / MULTISTEP, "Bokeo", "2010-08", 2)
    assert (result.model_name, result.model_version) == ("chapkit_simple_multistep_model", "0.1.5")
    assert (result.location, result.period, result.horizon) == ("Bokeo", "2010-08", 2)
    assert (result.last_data_period, result.n_samples, result.source) == ("2010-06", 100, "backtest")
    assert (result.policy_source, result.policy_name) == ("local_default", None)
    assert load_signal(DATA / "eval.nc", "Bokeo", "2012-11", 1).model_version is None  # "unknown" in the file


def test_a_given_policy_is_the_countrys():
    result = load_signal(DATA / MULTISTEP, "Bokeo", "2010-08", 2, levels=TWO_LEVELS, policy_name="Dengue")
    assert (result.policy_source, result.policy_name) == ("chap", "Dengue")
    assert [(level.name, level.rule.quantile, level.chance_needed) for level in result.levels] == [
        ("monitor", 0.75, 0.6), ("action", 0.95, 0.3)
    ]
    with pytest.raises(ValueError, match="no levels"):
        load_signals(DATA / MULTISTEP, levels=[])
    with pytest.raises(ValueError, match="needs levels"):
        load_signals(DATA / MULTISTEP, policy_name="Dengue")


def test_cases_from_the_split_on_change_nothing(tmp_path):
    with xr.open_dataset(DATA / MULTISTEP) as opened:
        changed = opened.load()
    after = changed["time_period"] >= "200912"
    changed["observed"] = changed["observed"].where(~after, 99_999.0)
    changed.to_netcdf(tmp_path / "changed.nc")

    levels = [make_level(seasonal(), name="s"), make_level(c_sum(), name="c")]  # one uses all years, one a window
    before, now = (load_signals(path, levels=levels) for path in (DATA / MULTISTEP, tmp_path / "changed.nc"))
    # made at or before the split: horizon 1 for 2009-12, horizon 2 for 2010-01, ...
    last = {1: "2009-12", 2: "2010-01", 3: "2010-02"}
    known = [r.period <= last[r.horizon] for r in before]
    assert [r for r, k in zip(before, known) if k] == [r for r, k in zip(now, known) if k]
    assert [r for r, k in zip(before, known) if not k] != [r for r, k in zip(now, known) if not k]


@pytest.mark.parametrize("cell, message", [
    (("Oslo", "2010-08", 1), "location 'Oslo'"),
    (("Bokeo", "2015-08", 1), "period '2015-08'"),
    (("Bokeo", "201008", 1), "period '201008'"),  # the file's way to write it, not the contract's
    (("Bokeo", "2010-08", 4), "horizon 4"),
    (("Bokeo", "2008-11", 2), "No forecast samples"),  # the first forecast starts in 2008-11
])
def test_a_forecast_the_file_does_not_have_raises(cell, message):
    with pytest.raises(ValueError, match=message):
        load_signal(DATA / MULTISTEP, *cell)


# ── made-up files: gaps, short histories and weeks ─────────────────────────────

def write_backtest(path, cases, targets, context=0):
    """A backtest with one forecast, made just before ``targets[0]``. ``cases``: {location: {period: cases}}.
    ``context``: the number of periods of history the file has room for."""
    history = sorted({period for reported in cases.values() for period in reported})
    values = np.full((len(cases), len(targets), len(targets), 10), np.nan)
    for i in range(len(targets)):
        values[:, i, i, :] = np.arange(10.0)
    xr.Dataset(
        {
            "forecast": (["location", "time_period", "horizon_distance", "sample"], values),
            "observed": (["location", "time_period"], np.ones((len(cases), len(targets)))),
            "historical_observed": (
                ["location", "historical_time_period"],
                [[reported.get(period, np.nan) for period in history] for reported in cases.values()],
            ),
        },
        coords={
            "location": list(cases), "time_period": targets, "sample": range(10),
            "horizon_distance": range(1, len(targets) + 1), "historical_time_period": history,
        },
        attrs={"model_name": "made_up", "future_weather_provider": "climatology", "chap_version": "2.10.0",
               "historical_context_periods": context},
    ).to_netcdf(path)
    return path


def months(first, last):
    return [p.strftime("%Y%m") for p in pd.period_range(first, last, freq="M")]


@pytest.fixture(scope="module")
def gaps(tmp_path_factory):
    """Cases from 2018-01 to 2021-10, so 2021 is partial. "Gaps" misses 2019-12 and the last two months."""
    full = {period: float(i) for i, period in enumerate(months("2018-01", "2021-10"))}
    with_gaps = {p: v for p, v in full.items() if p not in ("201912", "202109", "202110")}
    path = tmp_path_factory.mktemp("signal") / "gaps.nc"
    return write_backtest(path, {"Full": full, "Gaps": with_gaps}, ["202111", "202112", "202201"])


@pytest.mark.parametrize("params, full, with_gaps", [  # for November, December, January
    (percentile(), [3, 3, 3], [3, 2, 3]),              # 2018 to 2020: 2021 is not complete
    (percentile(years=2), [2, 2, 2], [2, 1, 2]),
    (percentile(years=None), [3, 3, 4], [3, 2, 4]),    # all years, also the partial one
    (seasonal(), [3, 3, 4], [3, 2, 4]),
    (c_sum(), [3, 2, 2], [2, 1, 1]),                   # no December 2020 or January 2018: a neighbour is outside
    (c_sum(years=2), [2, 1, 1], [1, 0, 0]),
    (c_sum(years=None), [3, 2, 2], [2, 1, 1]),
])
def test_baseline_years_used_with_gaps_and_a_partial_year(gaps, params, full, with_gaps):
    results = load_signals(gaps, levels=[make_level(params)])
    used = {name: [r.levels[0].baseline_years_used for r in results if r.location == name] for name in ("Full", "Gaps")}
    assert used == {"Full": full, "Gaps": with_gaps}
    # no years, no threshold; and the numbers behind a threshold are None, not 0
    for level in (r.levels[0] for r in results):
        assert (level.threshold is None) == (level.chance is None) == (level.baseline_years_used == 0)


def test_last_data_period_is_the_places_own(gaps):
    results = load_signals(gaps, cells=[("Gaps", "2022-01", 3), ("Full", "2021-11", 1)])
    assert [r.last_data_period for r in results] == ["2021-08", "2021-10"]  # and in the order asked for


@pytest.mark.parametrize("cases, params, last, used", [
    ({"A": {"202101": 1.0, "202102": 2.0}}, percentile(), "2021-02", 0),                  # no complete year
    ({"A": {}, "B": dict.fromkeys(months("2019-01", "2021-02"), 1.0)}, percentile(), None, 0),  # nothing reported
    ({"A": dict.fromkeys(months("2020-01", "2021-02"), 1.0)}, seasonal(), "2021-02", 1),  # one year has no std
])
def test_no_threshold_is_not_judged(tmp_path, cases, params, last, used):
    path = write_backtest(tmp_path / "short.nc", cases, ["202103"])
    result = load_signal(path, "A", "2021-03", 1, levels=[make_level(params)])
    (level,) = result.levels
    assert (level.threshold, level.chance, result.raised) == (None, None, None)
    assert (result.last_data_period, level.baseline_years_used) == (last, used)


@pytest.mark.parametrize("in_file, in_contract", [("W", "W"), ("SunW", "S")])
def test_weeks(tmp_path, in_file, in_contract):
    weeks = [f"{y}{in_file}{w:02d}" for y, n in ((2018, 52), (2019, 52), (2020, 53)) for w in range(1, n + 1)]
    cases = {"A": {week: float(i % 7) for i, week in enumerate(weeks)}}
    path = write_backtest(tmp_path / "weeks.nc", cases, [f"2021{in_file}01", f"2021{in_file}02"])
    levels = [make_level(percentile(), name="p"), make_level(c_sum(), name="c")]
    first, second = load_signals(path, levels=levels)
    assert (first.period, first.last_data_period) == (f"2021-{in_contract}01", f"2020-{in_contract}53")
    # C-SUM: week 1 of 2018 has no week before it
    assert [[level.baseline_years_used for level in r.levels] for r in (first, second)] == [[3, 2], [3, 3]]
    flags = reached_by_chap_core(*read(path), levels)
    assert [[level.reached for level in r.levels] for r in (first, second)] == [flags[k] for k in sorted(flags)]


@pytest.mark.parametrize("params, possible", [  # for November, December, January
    (c_sum(), [5, 4, 4]),
    (c_sum(years=2), [2, 1, 1]),
    (c_sum(years=None), [None] * 3),
    (percentile(), [None] * 3),
    (seasonal(), [None] * 3),
])
def test_c_sum_can_use_one_year_less_at_the_turn_of_the_year(gaps, params, possible):
    results = load_signals(gaps, levels=[make_level(params)])
    assert [r.levels[0].baseline_years_possible for r in results if r.location == "Gaps"] == possible


@pytest.mark.parametrize("last_year, missing, period, used, possible", [
    (2019, None, "2020-W52", 4, 4),          # 2019 ends with week 52
    (2020, None, "2021-W52", 5, 5),          # 2020 has a week 53, so all five years count
    (2020, "2018W52", "2021-W52", 4, 5),     # and one that is missing is missing
    (2020, None, "2021-W01", 4, 4),
])
def test_the_last_week_of_the_year_can_be_52_or_53(tmp_path, last_year, missing, period, used, possible):
    def weeks(year):
        return [f"{year}W{w:02d}" for w in range(1, (53 if year in (2015, 2020) else 52) + 1)]

    history = [w for year in range(last_year - 4, last_year + 1) for w in weeks(year) if w != missing]
    path = write_backtest(tmp_path / "weeks.nc", {"A": {w: float(i % 7) for i, w in enumerate(history)}}, weeks(last_year + 1))
    horizon = int(period[-2:])
    (level,) = load_signal(path, "A", period, horizon, levels=[make_level(c_sum())]).levels
    assert (level.baseline_years_used, level.baseline_years_possible) == (used, possible)


@pytest.mark.parametrize("params, first, context, warns", [
    (percentile(), "2015-01", 72, False),            # 2016 to 2020 are all there
    (percentile(years=6), "2015-01", 72, False),     # 2015 to 2020 too
    (percentile(years=7), "2015-01", 72, True),
    (c_sum(years=None), "2015-01", 72, True),
    (seasonal(), "2015-01", 72, True),
    (seasonal(), "2015-02", 72, False),              # there was room for more: this is all the history
])
def test_warns_when_the_file_may_have_too_little_history(tmp_path, caplog, params, first, context, warns):
    cases = {"A": dict.fromkeys(months(first, "2020-12"), 1.0)}
    path = write_backtest(tmp_path / "history.nc", cases, ["202101"], context)
    load_signals(path, levels=[make_level(params)])
    assert ("may look further back" in caplog.text) == warns


def test_the_default_policy_does_not_warn_on_the_example_files(caplog):
    for file in ("eval.nc", MULTISTEP):
        load_signals(DATA / file)
    assert caplog.text == ""


def test_periods_missing_between_forecasts_raise(tmp_path):
    """Stride 6 with 2 periods forecast: the cases of the 4 between are not in the file."""
    targets = ["202001", "202002", "202007", "202008"]
    values = np.full((1, 4, 2, 10), np.nan)
    for period, horizon in ((0, 0), (1, 1), (2, 0), (3, 1)):
        values[0, period, horizon] = np.arange(10.0)
    path = write_backtest(tmp_path / "one.nc", {"A": dict.fromkeys(months("2014-01", "2019-12"), 1.0)}, targets)
    with xr.open_dataset(path) as opened:
        file = opened.load()
    file = file.isel(horizon_distance=slice(2))
    file["forecast"] = file["forecast"].copy(data=values)
    file.to_netcdf(tmp_path / "stride.nc")

    # the first forecast has all its history
    assert load_signal(tmp_path / "stride.nc", "A", "2020-02", 2).last_data_period == "2019-12"
    for cells in (None, [("A", "2020-07", 1)]):
        with pytest.raises(ValueError, match="starting 2020-03-01, between two forecasts"):
            load_signals(tmp_path / "stride.nc", cells)
