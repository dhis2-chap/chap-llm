"""The facts layer for an evaluation result.

Re-exports what other code imports from ``chap_llm.facts.evaluation``. ``t`` is the
thresholds module itself, so tests can patch a threshold with
``monkeypatch.setattr(evaluation.t, ...)``.
"""

from chap_llm.facts.evaluation import _thresholds as t
from chap_llm.facts.evaluation.facts import (
    as_percent,
    build_evaluation_facts,
    classify_bias,
    classify_coverage,
    classify_error,
    classify_horizon_trend,
    classify_sensitivity,
    classify_specificity,
)

__all__ = [
    "as_percent",
    "build_evaluation_facts",
    "classify_bias",
    "classify_coverage",
    "classify_error",
    "classify_horizon_trend",
    "classify_sensitivity",
    "classify_specificity",
    "t",
]
