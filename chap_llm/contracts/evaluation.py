from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel

class AlertPolicyInfo(BaseModel):
    strategy: Literal["percentile"]
    quantile: float
    baseline_years_requested: int
    baseline_years_used: int        # min over all splits from filter_to_baseline()
    exceedance_threshold: float
    # local_default: chap-llm's own policy (75th percentile, 5 years, 0.5), when the caller gives none.
    # chosen: the signal policy the user chose, such as on the Modeling App's decision support setup.
    source: Literal["local_default", "chosen"]

class OutbreakCounts(BaseModel):
    tp: int
    fp: int
    fn: int
    tn: int

class OutbreakMetrics(BaseModel):
    counts: OutbreakCounts
    n_evaluated: int
    sensitivity: Optional[float]    # None if tp + fn == 0
    specificity: Optional[float]    # None if tn + fp == 0
    alert_policy: AlertPolicyInfo

class MetricSet(BaseModel):
    crps: float
    crps_norm: Optional[float]      # None in per_location and per_horizon
    mae: float
    ratio_above_truth: float
    coverage_10_90: float
    coverage_25_75: float

class LocationResult(BaseModel):
    location: str
    n_evaluated: int
    metrics: MetricSet              # crps_norm = None

class HorizonResult(BaseModel):
    horizon_distance: int
    n_evaluated: int
    metrics: MetricSet              # crps_norm = None

class BaselineComparison(BaseModel):
    """How the model compares with a simple baseline model on the same data and backtest, computed by chap-core's
    ``Metric.get_comparison``: the value the Modeling App's baseline check ("Does it beat a simple baseline?") shows."""
    baseline_model: str
    metric: Literal["crps"]
    skill_ratio: Optional[float]    # 1 - CRPS / baseline CRPS: 0.2 is 20% better, -0.1 is 10% worse; None if undefined


class EvaluationResult(BaseModel):
    schema_version: Literal["0.1"] = "0.1"

    # metadata
    model_name: str
    model_version: Optional[str]    # None if "unknown"
    n_splits: int
    max_horizon: int
    locations: list[str]

    # metrics
    global_metrics: MetricSet
    per_location: list[LocationResult]
    per_horizon: list[HorizonResult]

    # outbreak detection: outbreaks, signals and the signal policy
    outbreak_metrics: OutbreakMetrics

    # the comparison with a baseline model; None when no baseline evaluation was given
    baseline_comparison: Optional[BaselineComparison] = None
