"""Adapter: reads a chap backtest .nc file and returns SignalResult contracts.

Judges each forecast as chap-core's backtest scoring does (``label_cells``): thresholds come from
chap-core and use only the cases reported before the forecast was made. Nothing here reads what
happened afterwards. A live run can differ: it has the whole history, while a backtest file has
the last years only (6 by default), and it counts a year as complete when the last months are
there but blank.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from chap_core.assessment.evaluation import Evaluation
from chap_core.assessment.outbreak_metrics.scoring import _period_start, _splits
from chap_core.assessment.thresholds import get_threshold_strategy
from chap_core.assessment.thresholds.params import ThresholdParams
from chap_core.assessment.thresholds.percentile import filter_to_baseline, last_complete_year
from chap_core.database.signal_tables import SignalLevel
from chap_core.time_period import TimePeriod
from chap_core.time_period.vectorized import extract_year, season_column

from chap_llm.adapter.evaluation import default_signal_level
from chap_llm.contracts.signal import (
    CSumRule,
    LevelResult,
    PercentileRule,
    SeasonalRule,
    SignalResult,
    ThresholdRule,
)

logger = logging.getLogger(__name__)

Cell = tuple[str, str, int]  # location, period as in the contract ("2010-08"), horizon


# ── helpers ────────────────────────────────────────────────────────────────────

def _rule(params: ThresholdParams) -> ThresholdRule:
    (line,) = params.lines  # chap-core allows exactly one line in a signal level
    if params.type == "percentile":
        return PercentileRule(quantile=line, baseline_years_requested=params.baseline_years)
    if params.type == "seasonal":
        return SeasonalRule(std_multiplier=line)
    if params.type == "c_sum":
        return CSumRule(std_multiplier=line, baseline_years_requested=params.baseline_years)
    raise ValueError(f"Unknown threshold strategy {params.type!r}.")


def _contract_period(period_id: str) -> str:
    """"201008" -> "2010-08", "2024W3" -> "2024-W03"."""
    return TimePeriod.parse(period_id).to_string()


def _reported_cases(flat) -> pd.DataFrame:
    """Every reported value in the file, with the start of its period and of the ones beside it."""
    frames = [pd.DataFrame(f) for f in (flat.historical_observations, flat.observations) if f is not None]
    cases = pd.concat(frames, ignore_index=True)[["location", "time_period", "disease_cases"]]
    cases = cases.dropna(subset=["disease_cases"])
    periods = cases["time_period"].unique()
    for column, back in (("start", 0), ("previous", 1), ("next", -1)):
        cases[column] = pd.to_datetime(cases["time_period"].map({p: _period_start(p, back) for p in periods}))
    return cases


def _baseline(history: pd.DataFrame, params: ThresholdParams) -> pd.DataFrame:
    """The rows of ``history`` the strategy computes its thresholds from."""
    requested = getattr(params, "baseline_years", None)  # seasonal has none: it uses all years
    rows = history if requested is None else filter_to_baseline(history, requested)
    if params.type != "c_sum":
        return rows
    if requested is None:
        rows = rows[extract_year(rows["time_period"]) <= last_complete_year(history)]
    # C-SUM drops a period unless the ones before and after it are in the baseline too
    reported = set(zip(rows["location"], rows["start"]))
    complete = [
        (location, previous) in reported and (location, following) in reported
        for location, previous, following in zip(rows["location"], rows["previous"], rows["next"])
    ]
    return rows[np.array(complete, dtype=bool)]


def _first_missing_period(forecasts: pd.DataFrame) -> Optional[pd.Timestamp]:
    """Start of the first period between two forecast windows that no forecast covers, if any.

    After the first forecast, a file has the cases of the forecast periods only. A backtest that
    moves further between forecasts than it forecasts ahead (stride > n_periods) leaves periods out.
    """
    starts = {_period_start(p): _period_start(p, back=-1) for p in forecasts["time_period"].unique()}
    following = [after for after in starts.values() if after not in starts and after < max(starts)]
    return pd.Timestamp(min(following)) if following else None


def _needs_older_cases(history: pd.DataFrame, params: ThresholdParams) -> bool:
    """Whether the rule looks further back than the first whole year in ``history``."""
    requested = getattr(params, "baseline_years", None)
    if requested is None:
        return True
    first = history.sort_values("start")["time_period"].head(1)
    first_whole_year = extract_year(first)[0] + (season_column(first)[1][0] > 1)
    return bool(last_complete_year(history) - requested + 1 < first_whole_year)


def _judge_split(
    history: pd.DataFrame, period_ids: list[str], level: SignalLevel
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, int], int], frozenset[int]]:
    """One level's thresholds for the forecasts made at one time, by (location, period id); the
    past years behind them, by (location, calendar month or week); and ``_turn_of_the_year``."""
    params = level.threshold_params
    if history.empty:
        return {}, {}, frozenset()
    season_column(history["time_period"])  # raises for periods it cannot read, before the except below
    try:
        baseline = _baseline(history, params)
    except ValueError:  # filter_to_baseline: no complete year to look at yet
        return {}, {}, frozenset()
    if baseline.empty:
        return {}, {}, _turn_of_the_year(history, params)

    table = get_threshold_strategy(params.type)().compute(
        history[["location", "time_period", "disease_cases"]], period_ids, params
    )
    thresholds = dict(zip(zip(table["location"], table["period_id"]), table["threshold"]))
    years = pd.DataFrame({
        "location": baseline["location"].to_numpy(),
        "season": season_column(baseline["time_period"])[1],
        "year": extract_year(baseline["time_period"]),
    })
    years_used = years.groupby(["location", "season"])["year"].nunique().to_dict()
    return thresholds, years_used, _turn_of_the_year(history, params)


def _turn_of_the_year(history: pd.DataFrame, params: ThresholdParams) -> frozenset[int]:
    """The calendar months or weeks where C-SUM can use one year less than requested: the first,
    since the period before it is outside the first year, and the last of the last year."""
    if params.type != "c_sum" or params.baseline_years is None:
        return frozenset()
    if season_column(history["time_period"])[0] == "month":
        return frozenset({1, 12})
    # 28 December is always in the last week of its year, which is 52 or 53
    return frozenset({1, date(last_complete_year(history), 12, 28).isocalendar().week})


def _raise_unknown(cell: Cell, forecast_cells: Iterable[Cell]) -> None:
    """Say which part of ``cell`` the file does not have."""
    for name, value, known in zip(("location", "period", "horizon"), cell, zip(*forecast_cells)):
        if value not in known:
            raise ValueError(f"No forecast for {name} {value!r}. The file has: {sorted(set(known))}.")
    location, period, horizon = cell
    raise ValueError(f"No forecast samples for {location!r}, period {period}, at horizon {horizon}.")


# ── public API ─────────────────────────────────────────────────────────────────

def load_signals(
    nc_path: str | Path,
    cells: Optional[Iterable[Cell]] = None,
    levels: Optional[list[SignalLevel]] = None,
    policy_name: Optional[str] = None,
) -> list[SignalResult]:
    """Judge many forecasts of a backtest, opening the file and computing each threshold once.

    Args:
        nc_path: Path to the NetCDF evaluation file produced by ``chap eval``.
        cells: The forecasts to judge, as ``(location, period, horizon)`` with the period
            written as in the contract ("2010-08", "2024-W03"). None: every forecast in the file.
        levels: The country's signal policy, least to most severe (``policy_source`` "chap").
            None: chap-llm's default policy (``policy_source`` "local_default").
        policy_name: Name of the policy in ``levels``.

    Returns:
        One SignalResult per cell, in the order asked for; for all cells, sorted by location,
        period and horizon.

    Raises:
        ValueError: If the file has no forecast for a cell, the policy is not usable, or the file
            misses cases from between the forecasts.
    """
    if levels is None:
        if policy_name is not None:
            raise ValueError("policy_name names the policy in levels, so it needs levels.")
        policy_source, levels = "local_default", [default_signal_level()]
    else:
        policy_source = "chap"
        if not levels:
            raise ValueError("The signal policy has no levels.")

    evaluation = Evaluation.from_file(Path(nc_path))
    model = evaluation.metadata.model
    if model is None:
        raise ValueError(f"{nc_path} does not say which model made the forecast.")
    flat = evaluation.to_flat()
    cases = _reported_cases(flat)
    forecasts = pd.DataFrame(flat.forecasts)

    id_of = {_contract_period(p): p for p in forecasts["time_period"].unique()}
    period_of = {period_id: period for period, period_id in id_of.items()}
    samples = {
        (location, period_of[period_id], int(horizon)): values.to_numpy()
        for (location, period_id, horizon), values in forecasts.groupby(
            ["location", "time_period", "horizon_distance"]
        )["forecast"]
    }
    if cells is None:
        cells = sorted(samples)
    else:
        cells = list(cells)
        for cell in cells:
            if cell not in samples:
                _raise_unknown(cell, samples)

    # The split is the start of the first period forecast: only cases before it were known
    splits = {
        (period_of[row.time_period], int(row.horizon_distance)): row.split
        for row in _splits(forecasts).itertuples()
    }
    periods_by_split: dict[pd.Timestamp, set[str]] = {}
    for _, period, horizon in cells:
        periods_by_split.setdefault(splits[period, horizon], set()).add(id_of[period])

    missing = _first_missing_period(forecasts)
    if missing is not None and any(split > missing for split in periods_by_split):
        raise ValueError(
            f"The file has no cases for the period starting {missing.date()}, between two forecasts, so later "
            "forecasts cannot be judged. Run the backtest with a stride no larger than its number of forecast periods."
        )
    # chap eval stores a set number of periods before the first forecast. When they are all there,
    # the dataset probably had older ones. The first forecast judged has the least history.
    first_period = min(forecasts["time_period"].unique(), key=_period_start)
    oldest_stored = _period_start(first_period, back=evaluation.metadata.historical_context_periods)
    history = cases[cases["start"] < min(periods_by_split, default=pd.Timestamp.min)]
    if not history.empty and history["start"].min() <= oldest_stored:
        for level in levels:
            if _needs_older_cases(history, level.threshold_params):
                logger.warning(
                    "Signal level %r may look further back than the history in the file, so its threshold can "
                    "differ from Chap's. Run chap eval with more historical_context_years.", level.name
                )

    judged, last_reported = {}, {}
    for split, period_ids in periods_by_split.items():
        history = cases[cases["start"] < split]
        last_reported[split] = history.sort_values("start").groupby("location")["time_period"].last().to_dict()
        judged[split] = [_judge_split(history, sorted(period_ids), level) for level in levels]

    results = []
    for location, period, horizon in cells:
        split, period_id = splits[period, horizon], id_of[period]
        values = samples[location, period, horizon]
        season = int(season_column(pd.Series([period_id]))[1][0])
        last_period = last_reported[split].get(location)
        level_results = []
        for level, (thresholds, years_used, one_year_less) in zip(levels, judged[split]):
            threshold = thresholds.get((location, period_id), np.nan)
            known = bool(np.isfinite(threshold))
            level_results.append(LevelResult(
                name=level.name,
                rule=_rule(level.threshold_params),
                baseline_years_used=years_used.get((location, season), 0),
                baseline_years_possible=level.threshold_params.baseline_years - (season in one_year_less) if one_year_less else None,
                threshold=float(threshold) if known else None,
                chance=float(np.mean(values > threshold)) if known else None,
                chance_needed=level.alarm_threshold,
            ))
        results.append(SignalResult(
            model_name=model.name,
            model_version=None if model.version == "unknown" else model.version,
            location=location,
            period=period,
            horizon=horizon,
            last_data_period=None if last_period is None else _contract_period(last_period),
            n_samples=len(values),
            source="backtest",
            policy_source=policy_source,
            policy_name=policy_name,
            levels=level_results,
        ))
    return results


def load_signal(
    nc_path: str | Path,
    location: str,
    period: str,
    horizon: int,
    levels: Optional[list[SignalLevel]] = None,
    policy_name: Optional[str] = None,
) -> SignalResult:
    """Judge one forecast of a backtest. See :func:`load_signals` for the arguments."""
    return load_signals(nc_path, [(location, period, horizon)], levels, policy_name)[0]
