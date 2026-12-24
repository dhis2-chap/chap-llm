"""The facts layer for an XAI (LIME) result.

Re-exports what other code imports from ``chap_llm.facts.xai``. ``t`` is the thresholds
module itself, so tests can patch a cut-off with ``monkeypatch.setattr(xai.t, ...)``.
"""

from chap_llm.facts.xai import _thresholds as t
from chap_llm.facts.xai.facts import (
    INPUT_WORDS,
    FeatureSummary,
    build_xai_facts,
    classify_surrogate_fit,
    declared_by_model,
    declared_inputs,
    drivers_judged,
    input_words,
    median_r2,
    n_weighted_features,
    plain_name,
    recency,
    summarize_features,
)

__all__ = [
    "INPUT_WORDS",
    "FeatureSummary",
    "build_xai_facts",
    "classify_surrogate_fit",
    "declared_by_model",
    "declared_inputs",
    "drivers_judged",
    "input_words",
    "median_r2",
    "n_weighted_features",
    "plain_name",
    "recency",
    "summarize_features",
    "t",
]
