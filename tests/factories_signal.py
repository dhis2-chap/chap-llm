"""Hand-made SignalResult objects for tests (no chap-core run needed)."""

from chap_llm.contracts.signal import LevelResult, PercentileRule, SignalResult


def make_level(name="signal", chance=0.72, *, needed=0.5, quantile=0.75, requested=5, used=5, possible=None, threshold=40.0, rule=None):
    """One level. ``chance=None`` makes a level that could not be judged (no threshold)."""
    if chance is None:
        threshold, used = None, 0
    return LevelResult(
        name=name,
        rule=rule or PercentileRule(quantile=quantile, baseline_years_requested=requested),
        baseline_years_used=used, baseline_years_possible=possible, threshold=threshold, chance=chance, chance_needed=needed,
    )


def make_signal(*levels, **changes) -> SignalResult:
    """A clear signal at one level by default. Pass levels (least to most severe) or fields to change it."""
    fields = dict(
        model_name="chapkit_simple_multistep_model", location="Bokeo", period="2010-08", horizon=2,
        last_data_period="2010-06", n_samples=100, source="backtest", policy_source="local_default",
        levels=list(levels) or [make_level()],
    )
    return SignalResult(**(fields | changes))


# name -> result: the cases every lane should handle
CASES = {
    "clear signal": make_signal(),
    "just a signal": make_signal(make_level(chance=0.53)),
    "exactly at the limit": make_signal(make_level(chance=0.5)),
    "just no signal": make_signal(make_level(chance=0.47)),
    "rounds up to the limit": make_signal(make_level(chance=50 / 101), n_samples=101),  # 49.5 %, not reached
    "clearly no signal": make_signal(make_level(chance=0.04)),
    "short history": make_signal(make_level(used=2)),
    "threshold is zero": make_signal(make_level(threshold=0.0)),
    "no threshold": make_signal(make_level(chance=None)),
    "two levels, lower reached": make_signal(make_level("monitor", 0.81), make_level("action", 0.35, quantile=0.95, threshold=90.0)),
    "two levels, both reached": make_signal(make_level("monitor", 0.95), make_level("action", 0.66, quantile=0.95, threshold=90.0)),
    # the levels may ask for different chances, so a severe one can fire without the milder one
    "only the severe level": make_signal(make_level("monitor", 0.6, needed=0.8), make_level("action", 0.4, needed=0.3, quantile=0.95, threshold=90.0)),
}
