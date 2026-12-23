"""Hand-made LimeResult objects for tests (no chap-core run needed).

Two real examples, from the 2026-12-21 runs (FINDINGS §22), rounded to 3 decimals.
Bokeo, horizon 1, seeds 0-4, the same LIME settings (SETTINGS).

- "minimalist": minimalist_example_uv (linear regression on rainfall and mean_temperature
  only), trained on chap-core's example_data/laos_subset.csv (36 months). Good fit (R² about
  0.95). Rainfall and temperature are 1st and 2nd in every seed; the 11 features of inputs the
  model does not use (10 case-history segments and population) get small positive weights whose order changes from seed to seed.
- "multistep": chapkit_simple_multistep_model (random forest, 6 case lags, covariates rainfall
  and mean_temperature), trained on the large Laos data (16 provinces, 156 months). Weak fit
  (R² 0.13-0.44). Rainfall, recent cases (lag_0) and temperature point the same way in every
  seed; everything else is small and flips sign. Humidity is in the data but not used.

Both are public example data (ARCHITECTURE.md, "Development and prototyping").
"""

from chap_llm.contracts.xai import FeatureWeight, LimeResult, LimeRun, LimeSettings, SegmentSpan

# (seed, surrogate R², effective N, weights sorted by |coefficient|)
MINIMALIST_RUNS = [
    (0, 0.947, 297.9, [("mean_temperature", -3.312), ("rainfall", -2.645), ("disease_cases_lag_3", 0.233), ("disease_cases_lag_5", 0.206), ("disease_cases_lag_9", 0.194), ("disease_cases_lag_6", 0.184), ("disease_cases_lag_1", 0.172), ("disease_cases_lag_0", 0.146), ("disease_cases_lag_4", 0.146), ("disease_cases_lag_8", 0.096), ("population", 0.064), ("disease_cases_lag_2", 0.060), ("disease_cases_lag_7", 0.059)]),
    (1, 0.949, 297.8, [("mean_temperature", -3.328), ("rainfall", -2.602), ("disease_cases_lag_3", 0.268), ("disease_cases_lag_8", 0.230), ("population", 0.213), ("disease_cases_lag_4", 0.202), ("disease_cases_lag_2", 0.195), ("disease_cases_lag_7", 0.180), ("disease_cases_lag_6", 0.168), ("disease_cases_lag_9", 0.153), ("disease_cases_lag_0", 0.151), ("disease_cases_lag_1", 0.135), ("disease_cases_lag_5", 0.130)]),
    (2, 0.937, 298.2, [("mean_temperature", -3.166), ("rainfall", -2.499), ("disease_cases_lag_0", 0.246), ("disease_cases_lag_9", 0.234), ("disease_cases_lag_8", 0.227), ("disease_cases_lag_2", 0.209), ("disease_cases_lag_1", 0.198), ("disease_cases_lag_6", 0.181), ("population", 0.178), ("disease_cases_lag_5", 0.175), ("disease_cases_lag_3", 0.166), ("disease_cases_lag_7", 0.156), ("disease_cases_lag_4", 0.155)]),
    (3, 0.952, 297.8, [("mean_temperature", -3.291), ("rainfall", -2.633), ("disease_cases_lag_8", 0.285), ("disease_cases_lag_3", 0.278), ("disease_cases_lag_9", 0.267), ("disease_cases_lag_4", 0.220), ("disease_cases_lag_6", 0.183), ("disease_cases_lag_5", 0.181), ("disease_cases_lag_0", 0.170), ("disease_cases_lag_7", 0.160), ("population", 0.152), ("disease_cases_lag_2", 0.137), ("disease_cases_lag_1", 0.117)]),
    (4, 0.946, 298.1, [("mean_temperature", -3.320), ("rainfall", -2.539), ("disease_cases_lag_6", 0.210), ("disease_cases_lag_0", 0.191), ("disease_cases_lag_4", 0.183), ("population", 0.181), ("disease_cases_lag_3", 0.164), ("disease_cases_lag_2", 0.163), ("disease_cases_lag_7", 0.149), ("disease_cases_lag_5", 0.143), ("disease_cases_lag_1", 0.142), ("disease_cases_lag_9", 0.137), ("disease_cases_lag_8", 0.133)]),
]
# The faithfulness check came out the same in every seed of the minimalist run.
MINIMALIST_ELOSS = (1597.17, 1754.41, 157.24)

# (seed, surrogate R², effective N, delta_eloss, auc_top_k, auc_bottom_k, weights)
MULTISTEP_RUNS = [
    (0, 0.440, 298.2, 134.76, 171.97, 37.22, [("disease_cases_lag_0", 0.852), ("rainfall", -0.398), ("disease_cases_lag_8", 0.162), ("mean_temperature", -0.154), ("population", -0.135), ("disease_cases_lag_6", -0.076), ("disease_cases_lag_9", -0.062), ("disease_cases_lag_5", 0.041), ("mean_relative_humidity", 0.035), ("disease_cases_lag_1", -0.028), ("disease_cases_lag_2", -0.027), ("disease_cases_lag_7", -0.026), ("disease_cases_lag_3", 0.016), ("disease_cases_lag_4", 0.007)]),
    (1, 0.174, 298.4, 154.41, 213.59, 59.18, [("rainfall", -0.389), ("disease_cases_lag_0", 0.247), ("mean_temperature", -0.158), ("population", 0.101), ("disease_cases_lag_7", 0.088), ("disease_cases_lag_1", 0.087), ("mean_relative_humidity", 0.072), ("disease_cases_lag_3", 0.053), ("disease_cases_lag_8", -0.042), ("disease_cases_lag_6", -0.034), ("disease_cases_lag_5", 0.024), ("disease_cases_lag_9", 0.019), ("disease_cases_lag_2", -0.013), ("disease_cases_lag_4", 0.0)]),
    (2, 0.263, 298.4, 191.58, 221.57, 29.99, [("disease_cases_lag_0", 0.554), ("rainfall", -0.441), ("mean_temperature", -0.230), ("disease_cases_lag_2", 0.069), ("disease_cases_lag_6", -0.057), ("disease_cases_lag_8", 0.055), ("population", -0.032), ("disease_cases_lag_4", -0.023), ("disease_cases_lag_3", 0.019), ("mean_relative_humidity", -0.013), ("disease_cases_lag_5", 0.011), ("disease_cases_lag_1", 0.008), ("disease_cases_lag_7", -0.008), ("disease_cases_lag_9", 0.006)]),
    (3, 0.125, 298.4, -19.80, 113.84, 133.63, [("rainfall", -0.406), ("disease_cases_lag_7", -0.201), ("mean_temperature", -0.194), ("disease_cases_lag_0", 0.190), ("disease_cases_lag_2", -0.130), ("disease_cases_lag_8", 0.120), ("disease_cases_lag_5", 0.046), ("disease_cases_lag_3", -0.039), ("disease_cases_lag_6", 0.037), ("disease_cases_lag_4", -0.034), ("population", -0.027), ("disease_cases_lag_1", 0.024), ("disease_cases_lag_9", 0.021), ("mean_relative_humidity", -0.018)]),
    (4, 0.154, 298.4, 633.96, 667.75, 33.80, [("rainfall", -0.369), ("disease_cases_lag_0", 0.266), ("mean_temperature", -0.226), ("disease_cases_lag_3", 0.071), ("disease_cases_lag_1", 0.041), ("disease_cases_lag_7", -0.032), ("disease_cases_lag_4", 0.025), ("disease_cases_lag_5", -0.023), ("disease_cases_lag_8", -0.020), ("disease_cases_lag_2", -0.010), ("disease_cases_lag_6", -0.009), ("disease_cases_lag_9", 0.008), ("population", -0.005), ("mean_relative_humidity", 0.005)]),
]

# The time periods of each history segment, from chap-core's uniform segmenter
# (lag 0 = most recent; it also takes the months left over).
MINIMALIST_SEGMENTS = [(0, "2012-04", "2012-12")] + [
    (lag, first, last) for lag, (first, last) in enumerate([
        ("2012-01", "2012-03"), ("2011-10", "2011-12"), ("2011-07", "2011-09"), ("2011-04", "2011-06"),
        ("2011-01", "2011-03"), ("2010-10", "2010-12"), ("2010-07", "2010-09"), ("2010-04", "2010-06"),
        ("2010-01", "2010-03"),
    ], start=1)
]
MULTISTEP_SEGMENTS = [(0, "2009-04", "2010-12")] + [
    (lag, first, last) for lag, (first, last) in enumerate([
        ("2008-01", "2009-03"), ("2006-10", "2007-12"), ("2005-07", "2006-09"), ("2004-04", "2005-06"),
        ("2003-01", "2004-03"), ("2001-10", "2002-12"), ("2000-07", "2001-09"), ("1999-04", "2000-06"),
        ("1998-01", "1999-03"),
    ], start=1)
]

SETTINGS = LimeSettings(
    granularity=10, num_perturbations=300, surrogate="ridge",
    segmenter="uniform", sampler="background", weighter="pairwise",
)

EXAMPLES = {
    "minimalist": dict(
        model_name="minimalist_example_uv", training_data="chap-core example_data/laos_subset.csv",
        runs=[(seed, r2, n_eff, *MINIMALIST_ELOSS, weights) for seed, r2, n_eff, weights in MINIMALIST_RUNS],
        segments=MINIMALIST_SEGMENTS,
    ),
    "multistep": dict(
        model_name="chapkit_simple_multistep_model",
        training_data="climate-health-data lao/chap_LAO_admin1_monthly.csv (16 provinces, 1998-2010)",
        runs=MULTISTEP_RUNS, segments=MULTISTEP_SEGMENTS,
    ),
}


def weight(feature: str, coefficient: float) -> FeatureWeight:
    """A weight from a test feature name. The adapter takes the parts from chap-core; here they
    are read off the name, which is safe for these hand-written names only."""
    for marker, part in (("_lag_", "lag"), ("_fut_", "future_step")):
        if marker in feature:
            name, index = feature.rsplit(marker, 1)
            return FeatureWeight(feature=feature, input=name, coefficient=coefficient, **{part: int(index)})
    return FeatureWeight(feature=feature, input=feature, coefficient=coefficient)


def make_run(seed=0, weights=(("rainfall", -2.0), ("population", 0.1)), r2=0.95, n_eff=298.0, **kw) -> LimeRun:
    """One run. ``weights`` are (feature, coefficient) pairs, in any order (the contract sorts them)."""
    return LimeRun(
        seed=seed, weights=[weight(f, c) for f, c in weights],
        surrogate_r2=r2, effective_n=n_eff, **kw,
    )


def spans(rows) -> list[SegmentSpan]:
    """SegmentSpans from (lag, first period, last period) rows."""
    return [SegmentSpan(lag=lag, first_period=f, last_period=l) for lag, f, l in rows]


def make_lime_result(example="minimalist", *, runs=None, features_used_by_model=None, **kw) -> LimeResult:
    """A real example ("minimalist" or "multistep"). Pass ``runs`` (from make_run) for other cases,
    and ``features_used_by_model`` when the model declares its inputs (the target is then
    "disease_cases" unless given). The example's segment periods are kept only with its own
    runs; pass ``segment_periods`` for runs of your own."""
    ex = EXAMPLES[example]
    segments = None
    if runs is None:
        runs = [
            make_run(seed, weights, r2, n_eff, delta_eloss=d, auc_top_k=top, auc_bottom_k=bottom)
            for seed, r2, n_eff, d, top, bottom, weights in ex["runs"]
        ]
        # only the case history is segmented in both examples (rainfall and temperature are
        # single features), so only disease_cases has spans
        segments = {"disease_cases": spans(ex["segments"])}
    base = dict(
        model_name=ex["model_name"], model_version=None, training_data=ex["training_data"],
        location="Bokeo", horizon=1, settings=SETTINGS, runs=runs,
        features_used_by_model=features_used_by_model,
        segment_periods=segments,
    )
    if features_used_by_model is not None:
        base["target"] = "disease_cases"
    return LimeResult(**(base | kw))
