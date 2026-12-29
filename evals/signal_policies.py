"""The signal policies the signal inputs are judged against (evals/inputs.py).

A policy decides what counts as a signal, so it is part of an input's version: changing one here
gives its inputs a new hash, and earlier replies are not mixed with new ones.
"""

from __future__ import annotations

from typing import Optional

from chap_core.assessment.thresholds.params import CSumParams, PercentileParams, SeasonalParams, ThresholdParams
from chap_core.database.signal_tables import SignalLevel

from chap_llm.adapter.evaluation import default_signal_level


def _level(name: str, params: ThresholdParams) -> SignalLevel:
    return SignalLevel(name=name, output_code=name, threshold_params=params, alarm_threshold=0.5)


# name -> levels, least to most severe. None: chap-llm's default policy, for a country that has none.
POLICIES: dict[str, Optional[list[SignalLevel]]] = {
    "default": None,
    "two_levels": [
        _level("warning", PercentileParams(type="percentile", quantile=0.75)),
        _level("outbreak", PercentileParams(type="percentile", quantile=0.95)),
    ],
    "seasonal": [_level("signal", SeasonalParams(type="seasonal", std_multiplier=2.0))],
    "c_sum": [_level("signal", CSumParams(type="c_sum", std_multiplier=1.96, baseline_years=5))],
    # C-SUM needs the month before, which one year of past data does not have for January: not judged
    "c_sum_one_year": [_level("signal", CSumParams(type="c_sum", std_multiplier=1.96, baseline_years=1))],
}


def policy_version(name: str) -> str:
    """The policy's content as text, for the input hash. The default is written out, so a change to it counts."""
    return "".join(f"{level.model_dump_json()}\n" for level in POLICIES[name] or [default_signal_level()])
