"""The team's terms behind each fact of an XAI (LIME) result: which term in the
terminology a field or a caveat code is about.

Terms say what something means for the reader, not how chap-core computes it. ``None``
means no team term applies: a field that only structures the facts, or a concept the
terminology does not cover yet (main drivers, the surrogate fit). Whether the model declares
an input maps to ``covariate`` (an input variable used by a model). See
``chap_llm/facts/terms.py`` for where the terms come from; the tests in
``tests/facts/test_terms.py`` check every entry.
"""

from __future__ import annotations

# Field name in the facts -> term id, or None when no team term applies.
TERM_FOR_FIELD: dict[str, str | None] = {
    # structure of the facts: no term
    "audience": None,
    "result_type": None,
    "caveats": None,
    "name": None,          # the model's name, or a feature in plain words
    "version": None,
    "location": None,
    "n_seeds": None,
    # what is explained
    "model": "model",
    "forecast": "forecast",
    "horizon": "forecast",
    # what the forecast relies on: no team term yet
    "main_drivers": None,
    "direction": None,
    "declared_by_model": "covariate",
    "n_unreliable": None,
    "n_unreliable_inputs": None,
    "unreliable_features": None,
    "surrogate_fit": None,
    "status": None,
    "r2": None,
}

# Caveat code -> term id, or None when no team term applies.
TERM_FOR_CAVEAT: dict[str, str | None] = {
    "single_forecast": "forecast",
    "not_causal": None,
    "thresholds_unvalidated": None,
    "single_run": None,
    "too_few_runs": None,
    "too_few_features": None,
    "unreliable_inputs": None,
    "no_main_driver": None,
    "weak_surrogate_fit": None,
    "unused_inputs_weighted": "covariate",
    "declared_inputs_not_explained": "covariate",
}
