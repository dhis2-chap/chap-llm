"""Cut-offs used by the XAI facts layer.

PROVISIONAL, like the evaluation bands. They come from two 5-seed runs (FINDINGS §22):
minimalist_example_uv (median R² 0.95) and chapkit_simple_multistep_model (median R² 0.17).
Keep every cut-off here so it can be changed (or made configurable) in one place.
"""

# The main drivers are the steady features of the largest top group (by mean |coefficient|
# over the seeds) whose smallest member is at least this many times the median of the rest
# (and the two safeguards below hold). See facts.summarize_features.
# TODO: validate with reference group
MAIN_DRIVER_FACTOR = 3.0

# Safeguard 1: a main driver also has at least this share of the largest steady feature's
# mean |coefficient| (one sign in every seed), so a tiny weight next to zeros (0.001 next
# to 5.0) is not a main driver. A feature whose sign flips does not set this floor.
# TODO: validate with reference group
MIN_SHARE_OF_LARGEST = 0.1

# Safeguard 1b: every member also has at least this share of the largest feature overall,
# flipping or not, so 0.001 is not a main driver next to a flipping 5.0.
# TODO: validate with reference group
MIN_SHARE_OF_LARGEST_ANY = 0.01

# Safeguard 3: the rest (the features the group is compared with) has at least this many
# features, so a group is never judged against one or two features.
# TODO: validate with reference group
MIN_REST = 3

# Safeguard 2: with fewer features than this, a median says too little about what stands
# out, so no main driver is named (caveat too_few_features). Real runs have 10 or more:
# the history alone is split into ``granularity`` segments.
# TODO: validate with reference group
MIN_FEATURES = 5

# The surrogate fit is "weak" when the median surrogate R² over the seeds (rounded to
# R2_DECIMALS) is below this, else "good".
# TODO: validate with reference group
WEAK_FIT_R2 = 0.5
R2_DECIMALS = 2
