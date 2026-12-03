"""Hand-made EvaluationResult objects for tests (no chap-core data needed)."""

from chap_llm.contracts.evaluation import (
    AlertPolicyInfo,
    EvaluationResult,
    HorizonResult,
    LocationResult,
    MetricSet,
    OutbreakCounts,
    OutbreakMetrics,
)


def make_metrics(**kw) -> MetricSet:
    base = dict(
        crps=10.0, crps_norm=None, mae=12.0,
        ratio_above_truth=0.5, coverage_10_90=0.8, coverage_25_75=0.5,
    )
    return MetricSet(**(base | kw))


def make_result(
    *, tp=8, fp=2, fn=2, tn=18, sens="auto", spec="auto",
    baseline_used=5, n_splits=6, version="1.0", locations=("Vientiane", "Attapeu"),
    n_evaluated=30, horizons=((1, 10.0), (3, 10.0)), global_kw=None,
) -> EvaluationResult:
    sens = tp / (tp + fn) if sens == "auto" and tp + fn else (None if sens == "auto" else sens)
    spec = tn / (tn + fp) if spec == "auto" and tn + fp else (None if spec == "auto" else spec)
    return EvaluationResult(
        model_name="chap_ewars_v2", model_version=version, n_splits=n_splits,
        max_horizon=3, locations=list(locations),
        global_metrics=make_metrics(**({"crps_norm": 0.1} | (global_kw or {}))),
        per_location=[
            LocationResult(location=l, n_evaluated=10, metrics=make_metrics())
            for l in locations
        ],
        per_horizon=[
            HorizonResult(horizon_distance=h, n_evaluated=10, metrics=make_metrics(crps=c))
            for h, c in horizons
        ],
        outbreak_metrics=OutbreakMetrics(
            counts=OutbreakCounts(tp=tp, fp=fp, fn=fn, tn=tn),
            n_evaluated=n_evaluated, sensitivity=sens, specificity=spec,
            alert_policy=AlertPolicyInfo(
                strategy="percentile", quantile=0.75, baseline_years_requested=5,
                baseline_years_used=baseline_used, exceedance_threshold=0.5,
                source="local_default",
            ),
        ),
    )
