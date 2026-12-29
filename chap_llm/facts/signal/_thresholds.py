"""Limits used by the signal facts layer.

PROVISIONAL, like the evaluation bands and the XAI cut-offs. These are our own limits for
describing a result. The limits that decide whether a signal is raised are not here: they
belong to the signal policy, and come with the contract. Keep every limit here so it can be
changed (or made configurable) in one place.

TODO(expert group): every value below is a judgement call with no ground truth, so it is
ours only until the expert group decides it.
"""

# Set to True once the expert group has validated the limits below.
# While False, every judged signal carries the "thresholds_unvalidated" caveat.
THRESHOLDS_VALIDATED = False

# A chance closer to the chance needed than this is "just" reached or missed, as a share
# (0.10 = 10 percentage points). Exactly this far away is "clearly". Less when there is less
# room: with 95% needed, a chance can be at most 5 points above it.
# TODO(expert group): decide the distance.
JUST_DISTANCE = 0.10

# With few forecast samples the chance itself is uncertain, so the distance is at least this
# many standard errors: 10 points with 100 samples and 50% needed, 32 points with 10 samples.
# TODO(expert group): decide the number.
JUST_STANDARD_ERRORS = 2

# When the threshold rule asks for no number of years, fewer past years than this is a
# short baseline. 5 is the number chap-llm's default signal policy asks for.
# TODO(expert group): decide the minimum.
MIN_BASELINE_YEARS = 5
