"""The facts layer for a signal: one forecast judged against a signal policy.

Re-exports what other code imports from ``chap_llm.facts.signal``. ``t`` is the thresholds
module itself, so tests can patch a limit with ``monkeypatch.setattr(signal.t, ...)``.
"""

from chap_llm.facts.signal import _thresholds as t
from chap_llm.facts.signal.facts import (
    build_signal_facts,
    classify_margin,
    explained_level,
    has_short_baseline,
    percents,
)

__all__ = [
    "build_signal_facts",
    "classify_margin",
    "explained_level",
    "has_short_baseline",
    "percents",
    "t",
]
