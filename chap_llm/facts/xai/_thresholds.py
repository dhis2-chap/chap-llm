"""Cut-offs used by the XAI facts layer.

PROVISIONAL, like the evaluation bands. They come from three 5-seed runs (FINDINGS §22):
minimalist_example_uv (median R² 0.95), chapkit_simple_multistep_model (median R² 0.17) and
the same model with humidity. Keep every cut-off here so it can be changed (or made
configurable) in one place.

TODO(expert group): every value below is a judgement call with no ground truth, so it is
ours only until the expert group decides it. Each one says what we chose and why.
"""

# A main driver carries at least this share of the total weight: its mean |coefficient|
# over the seeds divided by the sum over all features. One number, so equal features are
# always treated alike and there is no cut between them (see facts.summarize_features).
# Chosen: 10%. In the real runs the main drivers carry 13-42% and every other feature at
# most 6%; 15% or 20% would drop temperature (13%) in the multistep runs.
# TODO(expert group): decide the share.
MAIN_DRIVER_SHARE = 0.10

# A feature over the share is a main driver only if its direction holds over the seeds:
# a one-sample t-test of its coefficients against 0, with the p-values adjusted
# (Benjamini-Hochberg) over the features over the share only, below this level.
# Chosen: 0.05, the usual level; adjusting over those features only, because the features
# below the share are never named, so testing them would only make the test stricter.
# TODO(expert group): decide the level and which features the adjustment covers.
DRIVER_TEST_LEVEL = 0.05

# With fewer seeds than this the test cannot be computed, so no main driver is named
# (caveat single_run). With 2-3 seeds the test is weak, so fewer features pass.
# TODO(expert group): decide whether 2 seeds are enough.
MIN_RUNS = 2

# With fewer features than this, a share says too little about what stands out, so no main
# driver is named (caveat too_few_features). Real runs have 10 or more: the history alone is
# split into ``granularity`` segments.
# TODO(expert group): decide the minimum.
MIN_FEATURES = 5

# The surrogate fit is "weak" when the median surrogate R² over the seeds (rounded to
# R2_DECIMALS) is below this, else "good".
# TODO(expert group): decide the cut-off.
WEAK_FIT_R2 = 0.5
R2_DECIMALS = 2
