"""The team's terms behind each fact of an evaluation result: which term in the
terminology a field or a caveat code is about.

The prompts and caveat sentences must use these terms in what the reader sees. Field
names may follow chap-core's code instead (for example ``alert_policy`` and
``n_alerts``, where the term is "signal policy" and "signal"). See
``chap_llm/facts/terms.py`` for where the terms come from.

Every field the evaluation facts emit and every evaluation caveat code needs an entry
here, so a new fact cannot be added without deciding which term it is about. ``None``
means there is no team term for it: either a field that only structures the facts
(``metadata``, ``locations``), or a concept the terminology does not cover yet
(``bias``, ``crps``). The tests in ``tests/facts/test_terms.py`` enforce all of this.
"""

from __future__ import annotations

# Field name in the facts -> term id, or None when no team term applies.
TERM_FOR_FIELD: dict[str, str | None] = {
    # structure of the facts: no term
    "audience": None,
    "result_type": None,
    "metadata": None,
    "caveats": None,
    "counts": None,
    "locations": None,
    "location": None,
    "n_locations": None,
    "n_evaluated": None,
    "by_horizon": None,
    "horizon_distance": None,
    "horizons": None,
    "max_horizon": None,
    "model_version": None,
    # the model and the backtest
    "model_name": "model",
    "baseline_comparison": "baseline-model",
    "baseline_model": "baseline-model",
    "difference_percent": "baseline-model",
    "skill_ratio": "baseline-model",
    "metric": None,  # the metric of the baseline comparison (CRPS): no team term yet
    "status": "baseline-model",  # baseline_comparison.status
    "n_splits": "backtest-parameters",
    # forecast accuracy: no team term yet
    "accuracy": None,
    "crps": None,
    "crps_norm": None,
    "mae": None,
    "error_level": None,
    "trend": None,
    "bias": None,
    "ratio_above_truth": None,
    # calibration and the bands
    "calibration": "calibration",
    "interval_coverage": "calibration",
    "coverage_10_90": "80-band",
    "coverage_10_90_class": "80-band",
    "coverage_10_90_nominal": "80-band",
    "coverage_10_90_percent": "80-band",
    "coverage_10_90_nominal_percent": "80-band",
    "coverage_25_75": "50-band",
    "coverage_25_75_class": "50-band",
    "coverage_25_75_nominal": "50-band",
    "coverage_25_75_percent": "50-band",
    "coverage_25_75_nominal_percent": "50-band",
    # outbreak detection
    "outbreak_detection": "outbreak",
    "n_outbreaks": "outbreak",
    "n_non_outbreaks": "outbreak",
    "tp": "outbreak",
    "tn": None,
    "fn": "missed-outbreak",
    "fp": "false-alarm",
    "n_alerts": "signal",
    "exceedance_threshold": "signal",
    "sensitivity": "sensitivity",
    "sensitivity_status": "sensitivity",
    "sensitivity_percent": "sensitivity",
    "specificity": "specificity",
    "specificity_status": "specificity",
    "specificity_percent": "specificity",
    "alert_policy": "signal-policy",
    "source": "signal-policy",
    "strategy": "outbreak-threshold",
    "quantile": "outbreak-threshold",
    "baseline_years_used": "outbreak-threshold",
    "baseline_years_requested": "outbreak-threshold",
}

# Caveat code -> term id, or None when no team term applies.
TERM_FOR_CAVEAT: dict[str, str | None] = {
    "backtest_only": "backtest",
    "thresholds_unvalidated": None,
    "short_baseline": "outbreak-threshold",
    "no_outbreaks": "outbreak",
    "few_outbreaks": "outbreak",
    "no_non_outbreaks": "specificity",
    "few_non_outbreaks": "specificity",
    "small_evaluation_sample": None,
    "few_splits": "backtest-parameters",
    "accuracy_unclassified": None,
    "model_version_unknown": "model",
}
