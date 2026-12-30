"""Hand-made signal facts, following the "Facts keys" table in ARCHITECTURE.md ("Signals").

Written out, so a test shows which facts it is about. ``test_steps.py`` checks that they have
the keys ``build_signal_facts`` gives, and tests/test_signal_pipeline.py uses the real ones.
"""

from __future__ import annotations

from typing import Any, Optional


def _chance(percent, needed, margin, level=None) -> dict[str, Any]:
    return {"level": level, "percent": percent, "needed_percent": needed, "margin": margin}


def _level(name, reached, percent, needed, margin) -> dict[str, Any]:
    return {"name": name, "reached": reached, "percent": percent, "needed_percent": needed, "margin": margin}


def _rule(strategy="percentile", setting=75, requested: Optional[int] = 5, used=5) -> dict[str, Any]:
    name = "percentile" if strategy == "percentile" else "std_multiplier"
    return {"strategy": strategy, name: setting, "baseline_years_requested": requested, "baseline_years_used": used}


_SIGNAL = ["signal_not_outbreak"]
_NO_SIGNAL = ["no_signal_not_safe"]

# example -> the parts that differ
_CASES: dict[str, dict[str, Any]] = {
    "clear_signal": dict(raised=True, chance=_chance(72, 50, "clearly_reached"), caveats=_SIGNAL),
    "just_signal": dict(raised=True, chance=_chance(53, 50, "just_reached"), caveats=[*_SIGNAL, "near_limit"]),
    # with 10 samples, 30 points is not enough to be clear
    "few_samples": dict(raised=True, chance=_chance(80, 50, "just_reached"), caveats=[*_SIGNAL, "near_limit"]),
    "at_the_limit": dict(raised=True, chance=_chance(50, 50, "just_reached"), caveats=[*_SIGNAL, "near_limit"]),
    "just_no_signal": dict(raised=False, chance=_chance(47, 50, "just_below"), caveats=[*_NO_SIGNAL, "near_limit"]),
    "decimal_no_signal": dict(raised=False, chance=_chance(49.5, 50, "just_below"), caveats=[*_NO_SIGNAL, "near_limit"]),
    "clearly_no_signal": dict(raised=False, chance=_chance(4, 50, "clearly_below"), caveats=_NO_SIGNAL),
    "not_judged": dict(raised=None, chance=None, rule=_rule(used=0), caveats=["not_judged"]),
    # seasonal needs two years: there is one, but no threshold
    "not_judged_some_years": dict(raised=None, chance=None, rule=_rule("seasonal", 2, None, 1), caveats=["not_judged"]),
    "short_history": dict(raised=True, chance=_chance(72, 50, "clearly_reached"), rule=_rule(used=2),
                          caveats=[*_SIGNAL, "short_baseline"]),
    # common in real forecasts: all, or none, of the forecast samples are above the threshold
    "full_chance": dict(raised=True, chance=_chance(100, 50, "clearly_reached"), rule=_rule(used=2),
                        caveats=[*_SIGNAL, "short_baseline"]),
    "zero_chance": dict(raised=False, chance=_chance(0, 50, "clearly_below"), caveats=_NO_SIGNAL),
    "zero_threshold": dict(raised=True, chance=_chance(72, 50, "clearly_reached"), caveats=_SIGNAL,
                           code_only=["zero_threshold"]),
    "seasonal": dict(raised=True, chance=_chance(72, 50, "clearly_reached"), rule=_rule("seasonal", 2, None, 8),
                     caveats=_SIGNAL),
    "c_sum": dict(raised=False, chance=_chance(4, 50, "clearly_below"), rule=_rule("c_sum", 1.96, 5, 5),
                  caveats=_NO_SIGNAL),
    # chap-core can use no more than 4 of the 5 years here, so there is no short_baseline
    "c_sum_january": dict(raised=False, chance=_chance(4, 50, "clearly_below"), rule=_rule("c_sum", 1.96, 5, 4),
                          period="2010-01", caveats=_NO_SIGNAL),
    "weekly": dict(raised=True, chance=_chance(72, 50, "clearly_reached"), period="2024-W03", caveats=_SIGNAL),
    "two_levels_lower": dict(
        raised=True, level="monitor", chance=_chance(81, 50, "clearly_reached", "monitor"), caveats=_SIGNAL,
        levels=[_level("monitor", True, 81, 50, "clearly_reached"), _level("action", False, 35, 50, "clearly_below")],
    ),
    "two_levels_just": dict(
        raised=True, level="monitor", chance=_chance(53, 50, "just_reached", "monitor"), caveats=[*_SIGNAL, "near_limit"],
        levels=[_level("monitor", True, 53, 50, "just_reached"), _level("action", False, 18, 50, "clearly_below")],
    ),
    "two_levels_only_severe": dict(
        raised=True, level="action", chance=_chance(40, 30, "clearly_reached", "action"), rule=_rule(setting=95),
        caveats=_SIGNAL,
        levels=[_level("monitor", False, 60, 80, "clearly_below"), _level("action", True, 40, 30, "clearly_reached")],
    ),
    "two_levels_no_signal": dict(
        raised=False, chance=_chance(47, 50, "just_below", "monitor"), caveats=[*_NO_SIGNAL, "near_limit"],
        levels=[_level("monitor", False, 47, 50, "just_below"), _level("action", False, 12, 50, "clearly_below")],
    ),
    "two_levels_one_not_judged": dict(
        raised=False, chance=_chance(47, 50, "just_below", "monitor"),
        caveats=[*_NO_SIGNAL, "near_limit", "level_not_judged"],
        levels=[_level("monitor", False, 47, 50, "just_below"), _level("action", None, None, 50, None)],
    ),
    "two_levels_not_judged": dict(
        raised=None, chance=None, rule=None, caveats=["not_judged"],
        levels=[_level("monitor", None, None, 50, None), _level("action", None, None, 50, None)],
    ),
}
EXAMPLES = tuple(_CASES)


def signal_facts(example: str, audience: str = "epidemiologist") -> dict[str, Any]:
    case = _CASES[example]
    rule = case.get("rule", _rule())
    rule = rule and dict(rule)
    if rule and audience != "epidemiologist":
        rule.pop("percentile", None)
        rule.pop("std_multiplier", None)
    # the limits for "just" are not used when nothing was judged
    always = ["backtest_signal", "default_policy"] + (["thresholds_unvalidated"] if case["chance"] else [])
    facts = {
        "result_type": "signal",
        "audience": audience,
        "model": {"name": "chapkit_simple_multistep_model", "version": "409ec80d"},
        "forecast": {"location": "Bokeo", "period": case.get("period", "2010-08"), "horizon": 2},
        "signal": {"raised": case["raised"], "level": case.get("level")},
        "chance": dict(case["chance"]) if case["chance"] else None,
        "threshold_rule": rule,
        "caveats": [*case["caveats"], *always],
        "caveats_code_only": list(case.get("code_only", [])),
    }
    if audience == "epidemiologist" and "levels" in case:
        facts["levels"] = [dict(level) for level in case["levels"]]
    return facts
