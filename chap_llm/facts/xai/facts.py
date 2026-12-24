"""Facts layer for XAI (LIME) results.

Turns a ``LimeResult`` into a classified, audience-filtered facts dict (the keys are in
ARCHITECTURE.md, "XAI (LIME)"). Everything here is plain code: no LLM call, no prose.

- Which features are main drivers is decided here, from all seeds together (see
  summarize_features; the cut-offs in _thresholds.py wait for the expert group).
- Every feature is named in plain words written by code. The LLM never sees chap-core's
  raw feature names (``disease_cases_lag_0``) or a coefficient: a coefficient's size is on
  a log scale, so no explanation states it; only its sign (the direction) is passed on.
- A value of ``None`` means "missing in the data" (never 0 or "").
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, sqrt
from statistics import mean, median
from typing import Any, Optional


from chap_llm.contracts.audience import Audience, validate_audience
from chap_llm.contracts.xai import FeatureWeight, LimeResult, SegmentSpan
from chap_llm.facts.xai import _thresholds as t

# relative float slack, so a feature exactly on the share cut-off stays a main driver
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
    ("up", "down", or None when the seeds do not all agree or a coefficient is 0).
    ``is_main_driver`` is None when nothing was judged (see ``drivers_judged``)."""

    weight: FeatureWeight          # the parts (coefficient from the first seed; not used)
    mean_abs: float
    direction: Optional[str]
    is_main_driver: Optional[bool]


def _direction(coefficients: list[float]) -> Optional[str]:
    if all(c > 0 for c in coefficients):
        return "up"
    if all(c < 0 for c in coefficients):
        return "down"
    return None  # the sign flips, or a coefficient is 0 (no direction)


def n_weighted_features(result: LimeResult) -> int:
    """The features with weight in at least one seed. A feature that is 0 in every seed
    does not count, so padding with zeros never makes a result judgeable."""
    return len({w.feature for run in result.runs for w in run.weights if w.coefficient != 0})


def drivers_judged(result: LimeResult) -> bool:
    """Whether main drivers are judged at all: there are at least ``MIN_FEATURES`` features
    with weight and ``MIN_RUNS`` seeds (the test needs more than one seed)."""
    return n_weighted_features(result) >= t.MIN_FEATURES and len(result.runs) >= t.MIN_RUNS


def summarize_features(result: LimeResult) -> list[FeatureSummary]:
    """Every feature, judged by the main-driver rule, largest mean |coefficient| first.

    A feature is a main driver when both hold:

    - it carries at least ``MAIN_DRIVER_SHARE`` of the total weight (its mean |coefficient|
      over the seeds divided by the sum over all features);
    - its direction holds over the seeds: the same sign in every seed, and a two-sided
      one-sample t-test of its coefficients against 0 is below ``DRIVER_TEST_LEVEL``. Each
      feature is tested on its own (no adjustment over a group): an adjustment over the
      features over the share would let one driver's growth push another feature below
      the share and so change this one's adjusted p-value.

    The first says how big a feature is, the second how sure we are. Both depend only on
    the feature's own numbers and the total, so equal features are always treated alike,
    and neither the order, the names, the scale nor a feature with weight 0 changes the
    result. The rule runs per feature, so each history segment is judged on its own.
    Nothing is judged without ``MIN_FEATURES`` features with weight and ``MIN_RUNS`` seeds;
    then ``is_main_driver`` is None for every feature.
    """
    coefficients: dict[str, list[float]] = {}
    parts: dict[str, FeatureWeight] = {}
    for run in result.runs:
        for w in run.weights:
            coefficients.setdefault(w.feature, []).append(w.coefficient)
            parts.setdefault(w.feature, w)
    mean_abs = {feature: mean(abs(c) for c in cs) for feature, cs in coefficients.items()}
    directions = {feature: _direction(cs) for feature, cs in coefficients.items()}
    order = sorted(mean_abs, key=lambda f: (-mean_abs[f], f))  # ties keep a fixed order: by name
    judged = drivers_judged(result)
    drivers = _main_drivers(coefficients, mean_abs, directions) if judged else set()
    return [
        FeatureSummary(
            weight=parts[feature],
            mean_abs=mean_abs[feature],
            direction=directions[feature],
            is_main_driver=(feature in drivers) if judged else None,
        )
        for feature in order
    ]


def _main_drivers(
    coefficients: dict[str, list[float]], mean_abs: dict[str, float], directions: dict[str, Optional[str]],
) -> set[str]:
    total = fsum(mean_abs.values())  # exact, so the order of the features cannot change it
    if total == 0:
        return set()
    return {
        f for f in mean_abs
        if mean_abs[f] >= t.MAIN_DRIVER_SHARE * total * (1 - _REL_TOL)
        and directions[f] is not None
        and _p_value(coefficients[f]) < t.DRIVER_TEST_LEVEL
    }


def _p_value(coefficients: list[float]) -> float:
    """Two-sided one-sample t-test of the coefficients against 0. 1.0 with fewer than two
    values (no test possible); with no spread, 0.0 for a value other than 0, else 1.0.

    Computed here rather than with ``scipy.stats.ttest_1samp``, which warns on near-equal
    values; silencing that needs ``warnings.catch_warnings``, which is not thread-safe.
    scipy is imported here, so code that never judges a LIME result does not load it.
    """
    from scipy.stats import t as t_distribution

    n = len(coefficients)
    if n < 2:
        return 1.0
    m = fsum(coefficients) / n
    variance = fsum((c - m) ** 2 for c in coefficients) / (n - 1)
    if variance == 0:
        return 0.0 if m != 0 else 1.0
    t_value = m / sqrt(variance / n)
    return float(2 * t_distribution.sf(abs(t_value), n - 1))


# ── surrogate fit ─────────────────────────────────────────────────────────────


def median_r2(result: LimeResult) -> float:
    """The median surrogate R² over the seeds, rounded to ``R2_DECIMALS``."""
    return round(median(run.surrogate_r2 for run in result.runs), t.R2_DECIMALS) + 0.0  # never -0.0


def classify_surrogate_fit(r2: float) -> str:
    """ "weak" when the (rounded) median R² is below ``WEAK_FIT_R2``, else "good"."""
    return "weak" if r2 < t.WEAK_FIT_R2 else "good"


# ── caveats ───────────────────────────────────────────────────────────────────


def declared_inputs(result: LimeResult) -> Optional[set[str]]:
    """The inputs the model declares (its target only if it lists it). None when the model
    declares no inputs."""
    if result.features_used_by_model is None:
        return None
    return set(result.features_used_by_model)


def declared_by_model(result: LimeResult, input_name: str) -> Optional[bool]:
    """Does the model declare that it uses this input? None when not known:

    - the model declares no inputs at all;
    - the input is the model's target (its own case history) and the model does not list
      it: chap-core's template lists covariates only, so nobody records whether a model
      reads its own case history. The contract requires the target with a declared list.
    """
    declared = declared_inputs(result)
    if declared is None:
        return None
    if input_name in declared:
        return True
    return None if input_name == result.target else False


def _caveats(
    result: LimeResult, summaries: list[FeatureSummary], fit_status: str, n_unreliable_inputs: Optional[int],
    audience: str,
) -> list[str]:
    """Machine-readable limitation codes. caveats.py turns them into sentences.

    ``unreliable_inputs``: for the epidemiologist, when any feature (an input, or a period
    of its history) is not a main driver; for the other audiences, who only get the count
    of data inputs, when that count is above 0.
    """
    drivers = [s for s in summaries if s.is_main_driver]
    codes = ["single_forecast", "not_causal"]
    if not t.THRESHOLDS_VALIDATED:
        codes.append("thresholds_unvalidated")  # the cut-offs in _thresholds.py are provisional
    n_runs = len(result.runs)
    if n_runs < t.MIN_RUNS:  # no main driver is named: both sentences say so
        codes.append("single_run" if n_runs == 1 else "too_few_runs")
    if n_weighted_features(result) < t.MIN_FEATURES:
        codes.append("too_few_features")
    if drivers_judged(result):
        # when nothing was judged, none is "unreliable" and none failed to stand out
        # a feature with no weight in any seed is not "not reliable": LIME gave it nothing
        # (declared_inputs_not_explained covers a declared one)
        weighted_non_drivers = any(not s.is_main_driver and s.mean_abs > 0 for s in summaries)
        some_unreliable = weighted_non_drivers if audience == "epidemiologist" else bool(n_unreliable_inputs)
        if some_unreliable:
            codes.append("unreliable_inputs")
        if not drivers:
            codes.append("no_main_driver")
    if fit_status == "weak":
        codes.append("weak_surrogate_fit")
    if any(declared_by_model(result, s.weight.input) is False for s in drivers):
        codes.append("unused_inputs_weighted")
    declared = declared_inputs(result)
    weighted = {s.weight.input for s in summaries if s.mean_abs > 0}
    if declared is not None and any(name not in weighted for name in declared):
        codes.append("declared_inputs_not_explained")
    return codes


# ── public entry point ────────────────────────────────────────────────────────


def build_xai_facts(result: LimeResult, audience: str) -> dict[str, Any]:
    """Judge a LIME result and select the facts the given audience needs.

    The returned dict is JSON-serializable and is what goes into both the prompt and
    ``ExplanationResponse.source_facts``. ``n_unreliable``, ``unreliable_features`` and the
    R² are for the epidemiologist only; ``n_unreliable_inputs`` is for every audience.
    """
    aud: Audience = validate_audience(audience)
    summaries = summarize_features(result)
    drivers = [s for s in summaries if s.is_main_driver]
    judged = drivers_judged(result)
    # when nothing was judged, nothing is called not reliable; nor is a feature with no
    # weight in any seed (LIME gave it nothing; declared_inputs_not_explained covers it)
    unreliable = [s for s in summaries if not s.is_main_driver and s.mean_abs > 0] if judged else []
    r2 = median_r2(result)
    fit_status = classify_surrogate_fit(r2)

    names = _input_names(result)

    def name(s: FeatureSummary) -> str:
        return plain_name(s.weight, result.segment_periods, names[s.weight.input])

    plain = {s.weight.feature: name(s) for s in summaries}
    if len(set(plain.values())) != len(plain):
        raise RuntimeError(f"Two features share a plain name: {sorted(plain.values())}")

    def driver(s: FeatureSummary) -> dict[str, Any]:
        return {
            "name": plain[s.weight.feature],
            "direction": s.direction,
            "declared_by_model": declared_by_model(result, s.weight.input),
        }

    facts: dict[str, Any] = {
        "result_type": "xai",
        "audience": aud,
        "model": {"name": result.model_name, "version": result.model_version},
        "forecast": {"location": result.location, "horizon": result.horizon},
        "n_seeds": len(result.runs),
        # None when nothing was judged (too few features or seeds); [] means judged, none found
        "main_drivers": [driver(s) for s in drivers] if judged else None,
    }
    # data inputs with no reliable effect at all: none of their parts is a main driver.
    # None when nothing was judged (too few features or seeds), never 0 for "not judged".
    driver_inputs = {s.weight.input for s in drivers}
    n_unreliable_inputs = len({s.weight.input for s in unreliable} - driver_inputs) if judged else None
    facts["n_unreliable_inputs"] = n_unreliable_inputs
    if aud == "epidemiologist":
        # Not by size: their order is noise, so a ranking would mislead. By input, then its
        # history segments (most recent first), then its forecast periods, then the whole input.
        in_order = sorted(unreliable, key=lambda s: (
            names[s.weight.input],
            0 if s.weight.lag is not None else 1 if s.weight.future_step is not None else 2,
            s.weight.lag if s.weight.lag is not None else s.weight.future_step or 0,
        ))
        unreliable_names = [plain[s.weight.feature] for s in in_order]
        # each feature that is not a main driver: an input, or a history or forecast period of one
        facts["n_unreliable"] = len(unreliable_names) if judged else None
        facts["unreliable_features"] = unreliable_names if judged else None
    facts["surrogate_fit"] = {"status": fit_status}
    if aud == "epidemiologist":
        facts["surrogate_fit"]["r2"] = r2
    facts["caveats"] = _caveats(result, summaries, fit_status, n_unreliable_inputs, aud)
    return facts
