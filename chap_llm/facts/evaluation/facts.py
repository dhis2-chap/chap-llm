"""Facts layer for evaluation results.

Turns an ``EvaluationResult`` into a classified, audience-filtered facts dict. Everything here is plain code: no LLM call, no prose.

Conventions for the returned dict:
- A key that is *absent* means "not relevant for this audience".
- A value of ``None`` means "missing in the data" (never 0 or "").
- Every classification is a machine-readable code; the prompt turns it into words.
- Derived metrics only: no raw case counts. The LLM runs where the deployer
  controls it (see ARCHITECTURE.md "Privacy"), so location names are kept.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from chap_llm.contracts.audience import Audience, validate_audience
from chap_llm.contracts.evaluation import (
    EvaluationResult,
    HorizonResult,
    MetricSet,
    OutbreakMetrics,
)
from chap_llm.facts.evaluation import _thresholds as t

DECIMALS = 3
_EPS = 1e-9  # float slack so values exactly on a band edge stay inside it


def _missing(x: Optional[float]) -> bool:
    """None or NaN. NaN makes every comparison False, so it must never reach a band check."""
    return x is None or math.isnan(x)


def _r(x: Optional[float]) -> Optional[float]:
    return None if _missing(x) else round(x, DECIMALS)


# Classifiers compare the ROUNDED value, i.e. exactly the number placed in the
# facts. Otherwise 0.2996 would be shown as 0.3 but classified as below 0.3.


# ── Classifiers (pure functions, individually tested) ─────────────────────────


def classify_error(crps_norm: Optional[float]) -> str:
    """Classify forecast accuracy from crps_norm (CRPS / observed range, lower is better)."""
    if _missing(crps_norm):
        return "unknown"
    crps_norm = round(crps_norm, DECIMALS)
    if crps_norm < t.CRPS_NORM_LOW_ERROR:
        return "low_error"
    if crps_norm < t.CRPS_NORM_MODERATE_ERROR:
        return "moderate_error"
    return "high_error"


def classify_bias(ratio_above_truth: Optional[float]) -> str:
    """Classify systematic forecast bias from ratio_above_truth.

    ratio_above_truth = share of samples above the observed value (0.5 = unbiased).
    Above 0.5 + tolerance → overestimates; below 0.5 − tolerance → underestimates.
    """
    if _missing(ratio_above_truth):
        return "unknown"
    deviation = round(ratio_above_truth, DECIMALS) - 0.5
    if deviation > t.BIAS_TOLERANCE + _EPS:
        return "overestimates"
    if -deviation > t.BIAS_TOLERANCE + _EPS:
        return "underestimates"
    return "unbiased"


def classify_coverage(observed: Optional[float], nominal: float) -> str:
    """Classify prediction-interval coverage by distance from the nominal target.

    Too wide → overdispersed (uninformative); too narrow → underdispersed (overconfident).
    """
    if _missing(observed):
        return "unknown"
    deviation = round(observed, DECIMALS) - nominal
    if deviation > t.COVERAGE_TOLERANCE + _EPS:
        return "intervals_too_wide"
    if -deviation > t.COVERAGE_TOLERANCE + _EPS:
        return "intervals_too_narrow"
    return "well_calibrated"


def _classify_rate(
    rate: Optional[float],
    n_events: int,
    *,
    min_events: int,
    high: float,
    moderate: float,
    too_few_code: str,
) -> str:
    """Shared logic for sensitivity and specificity (each passes its own bands).

    ``unknown``  -> rate is None (no events at all; must never be read as 0 or 1)
    ``too_few_*`` -> a rate exists but rests on too few events to judge
    """
    if _missing(rate):
        return "unknown"
    if n_events < min_events:
        return too_few_code
    rate = round(rate, DECIMALS)
    if rate >= high:
        return "high"
    if rate >= moderate:
        return "moderate"
    return "low"


def classify_sensitivity(rate: Optional[float], n_outbreaks: int) -> str:
    """Share of outbreaks that a signal was raised for."""
    return _classify_rate(
        rate,
        n_outbreaks,
        min_events=t.MIN_OUTBREAKS_TO_JUDGE,
        high=t.SENSITIVITY_HIGH,
        moderate=t.SENSITIVITY_MODERATE,
        too_few_code="too_few_outbreaks",
    )


def classify_specificity(rate: Optional[float], n_non_outbreaks: int) -> str:
    """Of the places and periods without an outbreak, the share that no signal was raised for (1 - false-alarm rate)."""
    return _classify_rate(
        rate,
        n_non_outbreaks,
        min_events=t.MIN_NON_OUTBREAKS_TO_JUDGE,
        high=t.SPECIFICITY_HIGH,
        moderate=t.SPECIFICITY_MODERATE,
        too_few_code="too_few_non_outbreaks",
    )


def classify_horizon_trend(per_horizon: list[HorizonResult]) -> str:
    """Does error grow with forecast horizon? Compares CRPS at the shortest and
    longest horizon."""
    if len(per_horizon) < 2:
        return "unknown"
    ordered = sorted(per_horizon, key=lambda h: h.horizon_distance)
    if _missing(ordered[0].metrics.crps) or _missing(ordered[-1].metrics.crps):
        return "unknown"
    first, last = round(ordered[0].metrics.crps, DECIMALS), round(ordered[-1].metrics.crps, DECIMALS)
    if first <= 0:
        return "unknown"
    return "degrades_with_horizon" if last / first >= t.HORIZON_DEGRADATION_RATIO else "stable"


# ── Section builders ──────────────────────────────────────────────────────────


def _metadata(r: EvaluationResult) -> dict[str, Any]:
    return {
        "model_name": r.model_name,
        "model_version": r.model_version,
        "n_splits": r.n_splits,
        "max_horizon": r.max_horizon,
        "n_locations": len(r.locations),
    }


def _accuracy(m: MetricSet, with_numbers: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"error_level": classify_error(m.crps_norm)}
    if with_numbers:
        out |= {"crps": _r(m.crps), "crps_norm": _r(m.crps_norm), "mae": _r(m.mae)}
    return out


def _calibration(m: MetricSet, with_numbers: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"bias": classify_bias(m.ratio_above_truth)}
    if with_numbers:
        out["ratio_above_truth"] = _r(m.ratio_above_truth)
    return out


def as_percent(share: Optional[float]) -> Optional[float]:
    """A share as a percentage, computed here so the LLM never converts: 0.833 -> 83.3.

    Epidemiologists expect coverage as a percentage, and every model from 7B up wrote
    it as one (eval runs 2026-12-17_ladder_*). Rounded from the rounded share, so the
    percentage always matches the share the reader also sees.
    """
    return None if _missing(share) else round(round(share, DECIMALS) * 100, DECIMALS - 2)


def _interval_coverage(m: MetricSet) -> dict[str, Any]:
    return {
        "coverage_10_90": _r(m.coverage_10_90),
        "coverage_10_90_percent": as_percent(m.coverage_10_90),
        "coverage_10_90_nominal": t.COVERAGE_NOMINAL_10_90,
        "coverage_10_90_nominal_percent": as_percent(t.COVERAGE_NOMINAL_10_90),
        "coverage_10_90_class": classify_coverage(m.coverage_10_90, t.COVERAGE_NOMINAL_10_90),
        "coverage_25_75": _r(m.coverage_25_75),
        "coverage_25_75_percent": as_percent(m.coverage_25_75),
        "coverage_25_75_nominal": t.COVERAGE_NOMINAL_25_75,
        "coverage_25_75_nominal_percent": as_percent(t.COVERAGE_NOMINAL_25_75),
        "coverage_25_75_class": classify_coverage(m.coverage_25_75, t.COVERAGE_NOMINAL_25_75),
    }


def _horizons(r: EvaluationResult) -> dict[str, Any]:
    return {
        "trend": classify_horizon_trend(r.per_horizon),
        "by_horizon": [
            {
                "horizon_distance": h.horizon_distance,
                "n_evaluated": h.n_evaluated,
                "crps": _r(h.metrics.crps),
                "mae": _r(h.metrics.mae),
                "bias": classify_bias(h.metrics.ratio_above_truth),
            }
            for h in sorted(r.per_horizon, key=lambda h: h.horizon_distance)
        ],
    }


def _locations(r: EvaluationResult) -> list[dict[str, Any]]:
    return [
        {
            "location": loc.location,
            "n_evaluated": loc.n_evaluated,
            "crps": _r(loc.metrics.crps),
            "mae": _r(loc.metrics.mae),
            "bias": classify_bias(loc.metrics.ratio_above_truth),
            "coverage_10_90_class": classify_coverage(
                loc.metrics.coverage_10_90, t.COVERAGE_NOMINAL_10_90
            ),
        }
        for loc in sorted(r.per_location, key=lambda x: x.location)
    ]


def _outbreak(
    o: OutbreakMetrics, *, with_counts: bool, with_rates: bool, full_policy: bool = True
) -> dict[str, Any]:
    c = o.counts
    n_outbreaks, n_non_outbreaks = c.tp + c.fn, c.tn + c.fp
    p = o.alert_policy
    out: dict[str, Any] = {}
    if with_counts:  # event counts and the confusion matrix; decision_maker gets neither
        out |= {
            "n_outbreaks": n_outbreaks,
            "n_non_outbreaks": n_non_outbreaks,
            "n_alerts": c.tp + c.fp,
            "n_evaluated": o.n_evaluated,
        }
    out |= {
        "sensitivity_status": classify_sensitivity(o.sensitivity, n_outbreaks),
        "specificity_status": classify_specificity(o.specificity, n_non_outbreaks),
    }
    if with_rates:
        out |= {"sensitivity": _r(o.sensitivity), "specificity": _r(o.specificity)}
    if with_counts:
        out["counts"] = {"tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn}
    # Always stated: the threshold strategy changes conclusions. The decision maker
    # gets the strategy and baseline length only, not the technical parameters.
    out["alert_policy"] = {
        "strategy": p.strategy,
        "baseline_years_requested": p.baseline_years_requested,
        "baseline_years_used": p.baseline_years_used,
    }
    if full_policy:
        out["alert_policy"] |= {
            "quantile": p.quantile,
            "exceedance_threshold": p.exceedance_threshold,
            "source": p.source,
        }
    return out


def _caveats(r: EvaluationResult) -> list[str]:
    """Machine-readable limitation codes. The prompt phrases them."""
    o, c = r.outbreak_metrics, r.outbreak_metrics.counts
    n_outbreaks, n_non_outbreaks = c.tp + c.fn, c.tn + c.fp
    codes = ["backtest_only"]  # explains past performance, not live signals
    if not t.BANDS_VALIDATED:
        codes.append("thresholds_unvalidated")  # our classification bands are provisional
    if o.alert_policy.baseline_years_used < o.alert_policy.baseline_years_requested:
        codes.append("short_baseline")
    if n_outbreaks == 0:
        codes.append("no_outbreaks")
    elif n_outbreaks < t.MIN_OUTBREAKS_TO_JUDGE:
        codes.append("few_outbreaks")
    if n_non_outbreaks == 0:
        codes.append("no_non_outbreaks")
    elif n_non_outbreaks < t.MIN_NON_OUTBREAKS_TO_JUDGE:
        codes.append("few_non_outbreaks")
    if o.n_evaluated < t.MIN_EVALUATED:
        codes.append("small_evaluation_sample")
    if r.n_splits < t.MIN_SPLITS:
        codes.append("few_splits")
    if r.global_metrics.crps_norm is None:
        codes.append("accuracy_unclassified")  # error_level is "unknown"; say why
    if r.model_version is None:
        codes.append("model_version_unknown")
    return codes


# ── Public entry point ────────────────────────────────────────────────────────


def classify_baseline_comparison(skill_ratio: Optional[float]) -> str:
    """The Modeling App's baseline check, in words: better above 0, the same at exactly 0, worse below 0
    (chap-blocks' ``baselineCheckStatus``), so the text and the check on the page always agree."""
    if _missing(skill_ratio):
        return "unknown"
    if skill_ratio > 0:
        return "better_than_baseline"
    if skill_ratio == 0:
        return "same_as_baseline"
    return "worse_than_baseline"


def _baseline_comparison(result: EvaluationResult, audience: str) -> Optional[dict[str, Any]]:
    """The comparison with a baseline model, or None when the caller gave no baseline evaluation.

    ``difference_percent`` is how much better or worse, as a positive percentage (the status says
    which), the way the app writes it: "11% worse than the seasonal median"."""
    c = result.baseline_comparison
    if c is None:
        return None
    out: dict[str, Any] = {"baseline_model": c.baseline_model, "status": classify_baseline_comparison(c.skill_ratio)}
    if audience in ("epidemiologist", "district_health_officer"):
        out["difference_percent"] = None if _missing(c.skill_ratio) else as_percent(abs(c.skill_ratio))
    if audience == "epidemiologist":
        out = {"baseline_model": c.baseline_model, "metric": c.metric.upper(), **{k: v for k, v in out.items() if k != "baseline_model"}}
        out["skill_ratio"] = _r(c.skill_ratio)
    return out


def build_evaluation_facts(result: EvaluationResult, audience: str) -> dict[str, Any]:
    """Classify an evaluation and select the facts the given audience needs.

    The returned dict is JSON-serializable and is what goes into both the prompt
    and ``ExplanationResponse.source_facts``.
    """
    aud: Audience = validate_audience(audience)
    g = result.global_metrics
    facts: dict[str, Any] = {
        "audience": aud,
        "result_type": "evaluation",
        "metadata": _metadata(result),
    }

    if aud == "epidemiologist":
        facts["accuracy"] = _accuracy(g, with_numbers=True)
        facts["calibration"] = _calibration(g, with_numbers=True)
        facts["interval_coverage"] = _interval_coverage(g)
        facts["horizons"] = _horizons(result)
        facts["locations"] = _locations(result)
        facts["outbreak_detection"] = _outbreak(
            result.outbreak_metrics, with_counts=True, with_rates=True
        )
        # Only the epidemiologist: the district health officer gets no percentages.
        facts["outbreak_detection"] |= {
            "sensitivity_percent": as_percent(result.outbreak_metrics.sensitivity),
            "specificity_percent": as_percent(result.outbreak_metrics.specificity),
        }
    elif aud == "district_health_officer":
        facts["accuracy"] = _accuracy(g, with_numbers=False)
        facts["calibration"] = _calibration(g, with_numbers=False)
        facts["outbreak_detection"] = _outbreak(
            result.outbreak_metrics, with_counts=True, with_rates=True
        )
    else:  # decision_maker: classes only, no metric jargon or counts
        facts["accuracy"] = _accuracy(g, with_numbers=False)
        facts["calibration"] = _calibration(g, with_numbers=False)
        facts["outbreak_detection"] = _outbreak(
            result.outbreak_metrics, with_counts=False, with_rates=False, full_policy=False
        )

    comparison = _baseline_comparison(result, aud)
    if comparison is not None:  # only when a baseline evaluation was given: no key means nothing to say
        facts["baseline_comparison"] = comparison
    facts["caveats"] = _caveats(result)
    return facts
