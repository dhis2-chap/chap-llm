"""Made-up edge cases for the reference group packs (CLIM-1881).

The real examples do not show every case a reply must handle. Each case here takes the
large Lao example and changes only what the case needs, so the other numbers stay
realistic. The counts always add up to the places and periods checked, and the rates
are computed from the counts, the same way chap-core does.

Edges the small Lao example already shows (no places and periods without an outbreak,
a short baseline, a small sample, few splits) are not repeated here.
"""

from __future__ import annotations

from chap_llm.contracts.evaluation import EvaluationResult, OutbreakCounts


def make_edge_cases(base: EvaluationResult) -> dict[str, tuple[str, EvaluationResult]]:
    """Name -> (what the case shows, the changed result). ``base`` is not changed."""
    return {
        "no_outbreaks_unrated_accuracy": (
            "no outbreaks in the test period, and accuracy that could not be rated",
            _with_counts(_with_global(base, crps_norm=None), tp=0, fn=0, fp=368, tn=778),
        ),
        "few_without_outbreak_worse_ahead": (
            "too few places and periods without an outbreak, and forecasts that get worse further ahead",
            _with_counts(_with_horizon_crps(base, [45.0, 60.0, 75.0]), tp=1102, fn=40, fp=1, tn=3),
        ),
        "strong_but_few_outbreaks": (
            "a model that looks strong, but with too few outbreaks to judge how many are caught",
            _with_counts(
                _with_metrics_everywhere(base, ratio_above_truth=0.5, coverage_10_90=0.8, coverage_25_75=0.5),
                tp=3, fn=1, fp=10, tn=1132,
            ),
        ),
    }


def _with_global(base: EvaluationResult, **metrics) -> EvaluationResult:
    return base.model_copy(update={"global_metrics": base.global_metrics.model_copy(update=metrics)})


def _with_metrics_everywhere(base: EvaluationResult, **metrics) -> EvaluationResult:
    """The same change for the whole result, each horizon and each location, so the
    tables do not contradict the summary."""
    def changed(rows):
        return [row.model_copy(update={"metrics": row.metrics.model_copy(update=metrics)}) for row in rows]

    return _with_global(base, **metrics).model_copy(update={
        "per_horizon": changed(base.per_horizon),
        "per_location": changed(base.per_location),
    })


def _with_horizon_crps(base: EvaluationResult, crps: list[float]) -> EvaluationResult:
    """New CRPS per horizon. MAE is scaled with it, so the two still fit together."""
    horizons = [
        h.model_copy(update={"metrics": h.metrics.model_copy(
            update={"crps": value, "mae": h.metrics.mae * value / h.metrics.crps})})
        for h, value in zip(sorted(base.per_horizon, key=lambda h: h.horizon_distance), crps, strict=True)
    ]
    return base.model_copy(update={"per_horizon": horizons})


def _with_counts(base: EvaluationResult, *, tp: int, fn: int, fp: int, tn: int) -> EvaluationResult:
    outbreaks, without = tp + fn, tn + fp
    metrics = base.outbreak_metrics.model_copy(update={
        "counts": OutbreakCounts(tp=tp, fp=fp, fn=fn, tn=tn),
        "n_evaluated": tp + fp + fn + tn,
        "sensitivity": tp / outbreaks if outbreaks else None,
        "specificity": tn / without if without else None,
    })
    return base.model_copy(update={"outbreak_metrics": metrics})
