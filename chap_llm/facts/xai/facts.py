"""Facts layer for XAI (LIME) results.

Turns a ``LimeResult`` into a classified, audience-filtered facts dict (the keys are in
ARCHITECTURE.md, "XAI (LIME)"). Everything here is plain code: no LLM call, no prose.

- Which features are main drivers is decided here, from all seeds together.
- Every feature is named in plain words written by code. The LLM never sees chap-core's
  raw feature names (``disease_cases_lag_0``) or a coefficient: a coefficient's size is on
  a log scale, so no explanation states it; only its sign (the direction) is passed on.
- A value of ``None`` means "missing in the data" (never 0 or "").
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Optional

from chap_llm.contracts.audience import Audience, validate_audience
from chap_llm.contracts.xai import FeatureWeight, LimeResult, SegmentSpan
from chap_llm.facts.xai import _thresholds as t

# relative float slack, so a feature exactly on the size cut-off stays a main driver
_REL_TOL = 1e-9

# Plain words for the inputs chap-core's example data has. Any other input falls back to
# its column name with the underscores as spaces (see input_words).
INPUT_WORDS: dict[str, str] = {
    "disease_cases": "cases",
    "rainfall": "rainfall",
    "mean_temperature": "temperature",
    "mean_relative_humidity": "humidity",
    "population": "population",
}


# ── plain names ───────────────────────────────────────────────────────────────


def input_words(input_name: str) -> str:
    """The input in plain words: "mean_temperature" -> "temperature"; an unknown column
    "soil_moisture" -> "soil moisture"."""
    if input_name in INPUT_WORDS:
        return INPUT_WORDS[input_name]
    return _column_words(input_name)


def _column_words(input_name: str) -> str:
    return " ".join(input_name.replace("_", " ").split())


def _input_names(result: LimeResult) -> dict[str, str]:
    """Each input of the result in plain words, unique and without underscores.

    - An input whose plain words drop a qualifier ("mean_temperature" -> "temperature")
      keeps it when another input's column words contain those words ("max_temperature"),
      so "temperature" never stands for one of several temperatures.
    - Two inputs whose words are still the same ("mean_temperature" and "temperature")
      keep their column words; if those collide too ("soil_moisture", "soil__moisture"),
      the later ones are numbered ("soil moisture (2)").
    """
    inputs = sorted({w.input for w in result.runs[0].weights})
    words = {}
    for name in inputs:
        plain, column = input_words(name), _column_words(name)
        others = [_column_words(other) for other in inputs if other != name]
        shared = plain != column and any(f" {plain} " in f" {other} " for other in others)
        words[name] = column if shared else plain
    taken = list(words.values())
    words = {name: (w if taken.count(w) == 1 else _column_words(name)) for name, w in words.items()}
    unique: dict[str, str] = {}
    for name in inputs:
        word, n = words[name], 1
        while word in unique.values():
            n += 1
            word = f"{words[name]} ({n})"
        unique[name] = word
    return unique


def _span(spans: Optional[list[SegmentSpan]], lag: int) -> Optional[SegmentSpan]:
    return next((span for span in spans or [] if span.lag == lag), None)


def recency(lag: int) -> str:
    """A history segment's place in time when its periods are unknown: lag 0 is
    "most recent period", lag 1 "2nd most recent period", and so on."""
    if lag == 0:
        return "most recent period"
    n = lag + 1
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} most recent period"


def plain_name(
    weight: FeatureWeight,
    segment_periods: Optional[dict[str, list[SegmentSpan]]],
    words: Optional[str] = None,
) -> str:
    """A feature in plain words, from its parts (never from its name).

    - a history segment: "cases in 2009-04 to 2010-12" (one period: "cases in 2012-04");
      when its periods are unknown, its place in time: "cases, most recent period",
      "cases, 2nd most recent period", so two segments never share a name;
    - a future input split per forecast period: "rainfall in forecast period 2";
    - a whole input: "rainfall".

    ``words`` is the input in plain words (default: ``input_words``).
    """
    words = words or input_words(weight.input)
    if weight.lag is not None:
        span = _span((segment_periods or {}).get(weight.input), weight.lag)
        if span is None:
            return f"{words}, {recency(weight.lag)}"
        if span.first_period == span.last_period:
            return f"{words} in {span.first_period}"
        return f"{words} in {span.first_period} to {span.last_period}"
    if weight.future_step is not None:
        return f"{words} in forecast period {weight.future_step}"
    return words


# ── main drivers ──────────────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False)  # compared and hashed by identity: FeatureWeight is not hashable
class FeatureSummary:
    """One feature over all seeds: its parts, its mean |coefficient| and its direction
    ("up", "down", or None when the seeds do not all agree or a coefficient is 0)."""

    weight: FeatureWeight          # the parts (coefficient from the first seed; not used)
    mean_abs: float
    direction: Optional[str]
    is_main_driver: bool


def _direction(coefficients: list[float]) -> Optional[str]:
    if all(c > 0 for c in coefficients):
        return "up"
    if all(c < 0 for c in coefficients):
        return "down"
    return None  # the sign flips, or a coefficient is 0 (no direction)


def summarize_features(result: LimeResult) -> list[FeatureSummary]:
    """Every feature, judged by the main-driver rule, largest mean |coefficient| first.

    A main driver has a mean |coefficient| over the seeds of at least
    ``MAIN_DRIVER_FACTOR`` times the median of the OTHER features' mean |coefficient|, and
    the same sign in every seed. The rule runs per feature, so each history segment is
    judged on its own. The baseline is the median of the SMALLER HALF of the other
    features, so large features cannot set it, however many of them there are (a model
    that leans on 7 of its 13 features still has them stand out).

    Two safeguards: a main driver also has at least ``MIN_SHARE_OF_LARGEST`` of the
    largest steady feature's mean |coefficient| (so 0.001 next to 5.0 is not one; a large
    feature whose sign flips does not set this floor), and with fewer than
    ``MIN_FEATURES`` features no feature is a main driver (caveat ``too_few_features``).
    """
    coefficients: dict[str, list[float]] = {}
    parts: dict[str, FeatureWeight] = {}
    for run in result.runs:
        for w in run.weights:
            coefficients.setdefault(w.feature, []).append(w.coefficient)
            parts.setdefault(w.feature, w)
    mean_abs = {feature: mean(abs(c) for c in cs) for feature, cs in coefficients.items()}
    enough_features = len(mean_abs) >= t.MIN_FEATURES
    steady = [mean_abs[f] for f, cs in coefficients.items() if _direction(cs) is not None]
    floor = t.MIN_SHARE_OF_LARGEST * max(steady, default=0.0)
    summaries = []
    for feature, cs in coefficients.items():
        direction = _direction(cs)
        others = sorted(size for other, size in mean_abs.items() if other != feature)
        smaller_half = others[:max(1, len(others) // 2)]
        cut_off = max(t.MAIN_DRIVER_FACTOR * median(smaller_half) if others else 0.0, floor)
        summaries.append(FeatureSummary(
            weight=parts[feature],
            mean_abs=mean_abs[feature],
            direction=direction,
            is_main_driver=(
                enough_features and direction is not None and mean_abs[feature] >= cut_off * (1 - _REL_TOL)
            ),
        ))
    # ties keep a fixed order: by feature name
    return sorted(summaries, key=lambda s: (-s.mean_abs, s.weight.feature))


# ── surrogate fit ─────────────────────────────────────────────────────────────


def median_r2(result: LimeResult) -> float:
    """The median surrogate R² over the seeds, rounded to ``R2_DECIMALS``."""
    return round(median(run.surrogate_r2 for run in result.runs), t.R2_DECIMALS) + 0.0  # never -0.0


def classify_surrogate_fit(r2: float) -> str:
    """ "weak" when the (rounded) median R² is below ``WEAK_FIT_R2``, else "good"."""
    return "weak" if r2 < t.WEAK_FIT_R2 else "good"


# ── caveats ───────────────────────────────────────────────────────────────────


def _caveats(result: LimeResult, summaries: list[FeatureSummary], fit_status: str) -> list[str]:
    """Machine-readable limitation codes. caveats.py turns them into sentences."""
    drivers = [s for s in summaries if s.is_main_driver]
    codes = ["single_forecast", "not_causal"]
    if len(result.runs) == 1:
        codes.append("single_run")
    if len(summaries) < t.MIN_FEATURES:
        # no feature was judged, so none is "unreliable" and none failed to stand out
        codes.append("too_few_features")
    else:
        if len(drivers) < len(summaries):
            codes.append("unreliable_inputs")
        if not drivers:
            codes.append("no_main_driver")
    if fit_status == "weak":
        codes.append("weak_surrogate_fit")
    declared = result.features_used_by_model
    if declared is not None and any(s.weight.input not in declared for s in drivers):
        codes.append("unused_inputs_weighted")
    weighted = {s.weight.input for s in summaries if s.mean_abs > 0}
    if declared is not None and any(name not in weighted for name in declared):
        codes.append("declared_inputs_not_explained")
    return codes


# ── public entry point ────────────────────────────────────────────────────────


def build_xai_facts(result: LimeResult, audience: str) -> dict[str, Any]:
    """Judge a LIME result and select the facts the given audience needs.

    The returned dict is JSON-serializable and is what goes into both the prompt and
    ``ExplanationResponse.source_facts``. ``unreliable_inputs`` and the R² are for the
    epidemiologist only.
    """
    aud: Audience = validate_audience(audience)
    summaries = summarize_features(result)
    drivers = [s for s in summaries if s.is_main_driver]
    judged = len(summaries) >= t.MIN_FEATURES
    # with too few features nothing was judged, so nothing is called not reliable
    unreliable = [s for s in summaries if not s.is_main_driver] if judged else []
    r2 = median_r2(result)
    fit_status = classify_surrogate_fit(r2)

    names = _input_names(result)
    declared = result.features_used_by_model

    def name(s: FeatureSummary) -> str:
        return plain_name(s.weight, result.segment_periods, names[s.weight.input])

    def driver(s: FeatureSummary) -> dict[str, Any]:
        # declared_by_model: does the model list this input? None when it lists none.
        return {
            "name": name(s),
            "direction": s.direction,
            "declared_by_model": None if declared is None else s.weight.input in declared,
        }

    facts: dict[str, Any] = {
        "result_type": "xai",
        "audience": aud,
        "model": {"name": result.model_name, "version": result.model_version},
        "forecast": {"location": result.location, "horizon": result.horizon},
        "n_seeds": len(result.runs),
        "main_drivers": [driver(s) for s in drivers],
    }
    # data inputs with no reliable effect at all: none of their parts is a main driver
    driver_inputs = {s.weight.input for s in drivers}
    facts["n_unreliable_inputs"] = len({s.weight.input for s in unreliable} - driver_inputs)
    if aud == "epidemiologist":
        # Not by size: their order is noise, so a ranking would mislead. By input, then its
        # history segments (most recent first), then its forecast periods, then the whole input.
        in_order = sorted(unreliable, key=lambda s: (
            names[s.weight.input],
            0 if s.weight.lag is not None else 1 if s.weight.future_step is not None else 2,
            s.weight.lag if s.weight.lag is not None else s.weight.future_step or 0,
        ))
        unreliable_names = [name(s) for s in in_order]
        if len(set(unreliable_names)) != len(unreliable_names):
            raise RuntimeError(f"Two features share a plain name: {unreliable_names}")
        # each input, or each period of an input's history, that is not a main driver
        facts["n_unreliable"] = len(unreliable_names)
        facts["unreliable_inputs"] = unreliable_names
    facts["surrogate_fit"] = {"status": fit_status}
    if aud == "epidemiologist":
        facts["surrogate_fit"]["r2"] = r2
    facts["caveats"] = _caveats(result, summaries, fit_status)
    return facts
