"""Facts layer for signals.

Turns a ``SignalResult`` into a classified, audience-filtered facts dict (the keys are in
ARCHITECTURE.md, "Signals"). Everything here is plain code: no LLM call, no prose.

- Privacy: an outbreak threshold is a number of cases and can equal one past year's reported
  count, so it is never in the facts, under any key. That it is zero is a case count too:
  that code goes in ``caveats_code_only``, which the prompt leaves out.
- Whether a level is reached comes from the contract, which follows chap-core's rule. Here
  we only say how close it was.
- A value of ``None`` means "missing" or "not judged" (never 0, False or "").
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from math import sqrt
from typing import Any, Optional

from chap_llm.contracts.audience import Audience, validate_audience
from chap_llm.contracts.signal import LevelResult, SignalResult
from chap_llm.facts.signal import _thresholds as t

# float slack: 0.6 - 0.5 is a little less than 0.1, but is exactly on the limit
_TOL = 1e-9


# ── which level, and how close ────────────────────────────────────────────────


def explained_level(result: SignalResult) -> Optional[LevelResult]:
    """The level ``chance`` is about: the one the signal carries, or without a signal the
    judged level closest to being reached: a level that was "just" missed before one that was
    clearly missed, so a close miss is never hidden; then the fewest percentage points
    missing; then the least severe. None when no level could be judged."""
    if result.level_reached is not None:
        return result.level_reached

    def distance(level: LevelResult) -> tuple[bool, float]:
        margin = classify_margin(level.chance, level.chance_needed, result.n_samples)
        # rounded, so float noise does not decide between two equal distances
        return margin != "just_below", round(level.chance_needed - level.chance, 9)

    return min((level for level in result.levels if level.chance is not None), key=distance, default=None)


def classify_margin(chance: float, needed: float, n_samples: int) -> str:
    """ "clearly_reached", "just_reached", "just_below" or "clearly_below". "just" is closer to
    the chance needed than the larger of ``JUST_DISTANCE`` and ``JUST_STANDARD_ERRORS``
    standard errors; exactly that far away is "clearly". With 95% needed a chance can be at
    most 5 points above it, so ``JUST_DISTANCE`` is never more than the room on that side:
    else no signal could be clear. A chance equal to the chance needed is always "just"."""
    room = 1 - needed if chance >= needed else needed
    standard_error = sqrt(needed * (1 - needed) / n_samples)
    limit = max(min(t.JUST_DISTANCE, room), t.JUST_STANDARD_ERRORS * standard_error)
    distance = abs(chance - needed)
    just = distance < limit - _TOL or distance <= _TOL
    if chance >= needed:
        return "just_reached" if just else "clearly_reached"
    return "just_below" if just else "clearly_below"


# ── percentages ───────────────────────────────────────────────────────────────


def _as_percent(share: float) -> Decimal:
    """Exact, from the number as written: 0.29 is 29, not 28.999999999999996."""
    return Decimal(str(share)) * 100


def _number(value: Decimal) -> int | float:
    """A whole number as an int, so the reader never sees "50.0"."""
    return int(value) if value == value.to_integral_value() else float(value)


def percents(chance: float, needed: float) -> tuple[int | float, int | float]:
    """Both shares as whole percentages, with as many decimals as it takes when rounding would
    mislead: a missed limit must not look reached (50 of 101 samples with 0.5 needed gives
    (49.5, 50)), and only none or all of the samples is 0 or 100 (996 of 1000 gives 99.6)."""
    exact = _as_percent(chance), _as_percent(needed)
    decimals = 0
    while True:
        shown = [value.quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP) for value in exact]
        # rounding keeps the order, so only a chance below the limit can end up equal to it
        side_is_clear = chance >= needed or shown[0] < shown[1]
        ends_are_true = all(new == old for new, old in zip(shown, exact) if new in (0, 100))
        if side_is_clear and ends_are_true:
            return _number(shown[0]), _number(shown[1])
        decimals += 1


def _chance_facts(level: LevelResult, n_samples: int) -> dict[str, Any]:
    if level.chance is None:
        needed_percent = percents(level.chance_needed, level.chance_needed)[1]
        return {"percent": None, "needed_percent": needed_percent, "margin": None}
    percent, needed_percent = percents(level.chance, level.chance_needed)
    return {
        "percent": percent,
        "needed_percent": needed_percent,
        "margin": classify_margin(level.chance, level.chance_needed, n_samples),
    }


# ── the threshold rule ────────────────────────────────────────────────────────


def _years_requested(level: LevelResult) -> Optional[int]:
    """None when the rule uses all past years there are; the seasonal rule always does."""
    return getattr(level.rule, "baseline_years_requested", None)


# C-SUM needs the period before and after too, so chap-core can never use the first year for the
# first period of a year, nor the last year for the last one. Week 52 is not the last week of
# every year, but the contract does not say which years were used, so it always counts as last.
_ONE_YEAR_LESS_WITH_C_SUM = ("01", "12", "W01", "W52", "S01", "S52")  # S: weeks from Sunday


def has_short_baseline(level: LevelResult, period: str) -> bool:
    """Fewer past years than the rule requests, or than ``MIN_BASELINE_YEARS`` when it
    requests no number. One year less is complete for C-SUM at the turn of the year."""
    requested = _years_requested(level)
    expected = t.MIN_BASELINE_YEARS if requested is None else requested
    if level.rule.strategy == "c_sum" and period[5:] in _ONE_YEAR_LESS_WITH_C_SUM:
        expected -= 1
    return level.baseline_years_used < expected


def _rule_facts(level: LevelResult, audience: Audience) -> dict[str, Any]:
    """How the threshold is set. Never the threshold itself."""
    facts: dict[str, Any] = {"strategy": level.rule.strategy}
    if audience == "epidemiologist":
        if level.rule.strategy == "percentile":
            facts["percentile"] = _number(_as_percent(level.rule.quantile))
        else:
            facts["std_multiplier"] = level.rule.std_multiplier
    facts["baseline_years_requested"] = _years_requested(level)
    facts["baseline_years_used"] = level.baseline_years_used
    return facts


# ── caveats ───────────────────────────────────────────────────────────────────


def _caveats(result: SignalResult, level: Optional[LevelResult], margin: Optional[str]) -> list[str]:
    """Machine-readable limitation codes the LLM may see. caveats.py turns them into sentences.
    ``level`` is the level in ``chance``, None when nothing was judged; then nothing is said
    about its margin or its past data, since there is no threshold to be unsure about."""
    if level is None:
        codes = ["not_judged"]
    else:
        codes = ["signal_not_outbreak" if result.raised else "no_signal_not_safe"]
        if margin in ("just_reached", "just_below"):
            codes.append("near_limit")
        if has_short_baseline(level, result.period):
            codes.append("short_baseline")
        if any(other.chance is None for other in result.levels):
            codes.append("level_not_judged")
    if result.source == "backtest":
        codes.append("backtest_signal")
    if result.policy_source == "local_default":
        codes.append("default_policy")
    if level is not None and not t.THRESHOLDS_VALIDATED:
        codes.append("thresholds_unvalidated")  # the limits in _thresholds.py are provisional
    return codes


# ── public entry point ────────────────────────────────────────────────────────


def build_signal_facts(result: SignalResult, audience: str) -> dict[str, Any]:
    """Judge a signal result and select the facts the given audience needs.

    The returned dict is JSON-serializable and becomes ``ExplanationResponse.source_facts``.
    Use ``chap_llm.facts.caveats.facts_for_llm`` before giving it to an LLM: it leaves out
    ``caveats_code_only``.
    """
    aud: Audience = validate_audience(audience)
    level = explained_level(result)
    several_levels = len(result.levels) > 1
    chance = None
    if level is not None:
        # the name also without a signal: each level has its own threshold and chance needed
        chance = {"level": level.name if several_levels else None, **_chance_facts(level, result.n_samples)}

    facts: dict[str, Any] = {
        "result_type": "signal",
        "audience": aud,
        "model": {"name": result.model_name, "version": result.model_version},
        "forecast": {"location": result.location, "period": result.period, "horizon": result.horizon},
        "signal": {
            "raised": result.raised,
            "level": result.level_reached.name if result.raised and several_levels else None,
        },
        "chance": chance,
    }
    if aud == "epidemiologist" and several_levels:
        facts["levels"] = [
            {"name": each.name, "reached": each.reached, **_chance_facts(each, result.n_samples)}
            for each in result.levels
        ]
    # each level has its own rule, so with several levels and none judged there is not one to give
    rule_level = level or (None if several_levels else result.levels[0])
    facts["threshold_rule"] = _rule_facts(rule_level, aud) if rule_level else None
    facts["caveats"] = _caveats(result, level, chance and chance["margin"])
    # caveats.CODE_ONLY_KEY, written out here because caveats.py imports this package
    zero_threshold = level is not None and level.threshold < 1  # an outbreak is more cases than the threshold
    facts["caveats_code_only"] = ["zero_threshold"] if zero_threshold else []
    return facts
