"""Classification bands used by the facts layer.

PROVISIONAL. These are our own interpretation bands, not chap-core's (chap-core
owns the outbreak thresholds and signal levels, which we reuse via the adapter). Whether one
set of bands is valid across diseases, countries and temporal resolutions is an
open question for the reference group. Keep every band here so it can be changed
(or made configurable) in one place.
"""

# Set to True once the reference group has validated the bands below (CLIM-1881).
# While False, every explanation carries the "thresholds_unvalidated" caveat.
BANDS_VALIDATED = False

# crps_norm = CRPS / (max - min of observed values in the dataset).
# 1.0 means the average CRPS equals the whole observed range. It is NOT a
# comparison against a baseline model.
# TODO: validate with reference group (CLIM-1881) — these are placeholders only,
# and 0.3 / 0.6 may well be too lenient.
CRPS_NORM_LOW_ERROR = 0.3           # below -> "low_error"
CRPS_NORM_MODERATE_ERROR = 0.6      # below -> "moderate_error", else "high_error"

# ratio_above_truth: share of samples above the observed value. 0.5 = unbiased.
BIAS_TOLERANCE = 0.1                # |ratio - 0.5| <= tol -> "unbiased"
# TODO: validate with reference group (CLIM-1881)

# Coverage of the 80% band (10th to 90th percentile) and the 50% band (25th to 75th).
COVERAGE_NOMINAL_10_90 = 0.80
COVERAGE_NOMINAL_25_75 = 0.50
COVERAGE_TOLERANCE = 0.1  # TODO: validate with reference group (CLIM-1881)

# Sensitivity (share of real outbreaks caught) and specificity (share of
# non-outbreak periods without a false alarm) have separate bands: a specificity
# of 0.7 means 30 % false alarms, which is not "moderate" in the same sense as a
# sensitivity of 0.7.
# TODO: validate with reference group (CLIM-1881)
SENSITIVITY_HIGH = 0.8              # >= -> "high"
SENSITIVITY_MODERATE = 0.5          # >= -> "moderate", else "low"
SPECIFICITY_HIGH = 0.9              # >= -> "high"
SPECIFICITY_MODERATE = 0.7          # >= -> "moderate", else "low"

# Evidence thresholds (below these, rates are flagged as unreliable).
# TODO: validate with reference group (CLIM-1881)
MIN_OUTBREAKS_TO_JUDGE = 5          # needed to judge sensitivity
MIN_NON_OUTBREAKS_TO_JUDGE = 5      # needed to judge specificity
MIN_EVALUATED = 30                  # evaluated (location, period) cells
MIN_SPLITS = 3

# Horizon trend: crps at longest horizon / crps at shortest horizon.
# TODO: validate with reference group (CLIM-1881) — depends on disease and temporal resolution.
HORIZON_DEGRADATION_RATIO = 1.25
