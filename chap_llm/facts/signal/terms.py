"""The team's terms behind each fact of a signal: which term in the terminology a field or a
caveat code is about.

``None`` means no team term applies: a field that only structures the facts, or a concept the
terminology does not cover. See ``chap_llm/facts/terms.py`` for where the terms come from; the
tests in ``tests/facts/test_terms.py`` check every entry.
"""

from __future__ import annotations

# Field name in the facts -> term id, or None when no team term applies.
TERM_FOR_FIELD: dict[str, str | None] = {
    # structure of the facts: no term
    "audience": None,
    "result_type": None,
    "caveats": None,
    "caveats_code_only": None,
    "name": None,          # the model's name, or a level's
    "version": None,
    "location": None,
    # what is explained
    "model": "model",
    "forecast": "forecast",
    "period": "forecast",
    "horizon": "forecast",
    # the signal, and the chance that decides it
    "signal": "signal",
    "raised": "signal",
    "level": "signal-policy",    # in signal: the one reached; in chance: the one it is about
    "levels": "signal-policy",
    "reached": "signal-policy",
    "chance": "signal",
    "percent": "signal",
    "needed_percent": "signal-policy",
    "margin": None,
    # how the outbreak threshold is set
    "threshold_rule": "outbreak-threshold",
    "strategy": "outbreak-threshold",
    "percentile": "outbreak-threshold",
    "std_multiplier": "outbreak-threshold",
    "baseline_years_requested": "outbreak-threshold",
    "baseline_years_used": "outbreak-threshold",
}

# Caveat code -> term id, or None when no team term applies.
TERM_FOR_CAVEAT: dict[str, str | None] = {
    "signal_not_outbreak": "signal",
    "no_signal_not_safe": "missed-outbreak",
    "not_judged": "outbreak-threshold",
    "near_limit": "signal",
    "short_baseline": "outbreak-threshold",
    "zero_threshold": "outbreak-threshold",
    "level_not_judged": "signal-policy",
    "backtest_signal": "backtest",
    "default_policy": "signal-policy",
    "thresholds_unvalidated": None,
}
