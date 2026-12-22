"""Cut-offs used by the XAI facts layer.

PROVISIONAL, like the evaluation bands. They come from two 5-seed runs (FINDINGS §22):
minimalist_example_uv (median R² 0.95) and chapkit_simple_multistep_model (median R² 0.17).
Keep every cut-off here so it can be changed (or made configurable) in one place.
"""

# Set to True once the reference group has validated the cut-offs below.
# While False, every explanation carries the "thresholds_unvalidated" caveat.
THRESHOLDS_VALIDATED = False

# A feature is a main driver when its mean |coefficient| over the seeds is at least this
# many times the median of all features' mean |coefficient| (and its sign agrees in every seed).
# TODO: validate with reference group
MAIN_DRIVER_FACTOR = 3.0

# The surrogate fit is "weak" when the median surrogate R² over the seeds (rounded to
# R2_DECIMALS) is below this, else "good".
# TODO: validate with reference group
WEAK_FIT_R2 = 0.5
R2_DECIMALS = 2
