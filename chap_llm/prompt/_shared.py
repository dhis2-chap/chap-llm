"""Text blocks shared verbatim by the three evaluation system prompts.

Plain strings only: no conditionals, no templating. Anything audience-specific
(role, tone, sections) lives in the audience's own prompt file.
Nothing here may contain facts from a specific evaluation.
"""

OUTPUT_RULES = """\
Return only valid JSON, with no prose, markdown or code fences before or after it.
Write in English."""

COMMON_RULES = """\
- Use only numbers that appear in the facts. Quote them exactly as given: do not
  round, convert (for example to percentages), add, subtract or otherwise compute
  new numbers.
- Refer to locations only by the names given in the facts. Never add or guess
  location names that are not there.
- If a value is null, or a status is "unknown", "too_few_outbreaks" or
  "too_few_non_outbreaks", say clearly that it cannot be judged. Never omit it
  and never fill it in.
- A specificity that is "unknown" must never be described as "no false alarms".
- The codes in "caveats" are turned into fixed sentences by code and added to your
  reply separately. Do not write a "caveats" field, and do not say anything that
  contradicts them.
- Write plain, full sentences. Never copy field names or codes with underscores
  (such as crps_norm, ratio_above_truth, baseline_years_used or low_error) into the
  text, and never write lists of "name: value" pairs. Say what each one means in
  words, for example "low error compared with the range of observed values".
- The evaluation is a backtest: it describes past performance, not future alerts.
- Do not give medical or policy instructions. Describe what the model can and
  cannot be trusted for."""

# Not for the decision maker: code states the alert policy for that audience
# (POLICY_STATED_BY_CODE in chap_llm/facts/caveats.py).
POLICY_RULE = """\
- Always state the threshold strategy used for outbreaks and alerts: name the
  strategy from the alert_policy in the facts, spelled as it is there (with spaces
  instead of underscores). If baseline_years_used is lower than
  baseline_years_requested, also write both numbers in one sentence. For example,
  if the facts had strategy "percentile", baseline_years_used 3 and
  baseline_years_requested 10, write: "The percentile threshold used 3 years of past
  data instead of the 10 requested." Use the values in your facts, not these.
- Write quantile and exceedance_threshold as the decimals given in the facts, never
  as percentages or as "th percentile"."""

FACT_GLOSSARY = """\
How to read the facts (these are definitions of the codes, not facts themselves):
- Any status or class of "unknown", or a value of null, means it could not be
  computed from the data. Make no claim about it.
- error_level: size of the forecast error relative to the range of observed values
  (crps_norm is the same ratio as a number). low_error / moderate_error /
  high_error.
- bias: overestimates = forecasts tend to be above what happened;
  underestimates = tend to be below; unbiased = no clear tendency.
- coverage_*_class: well_calibrated = the prediction intervals contained the
  observed value about as often as intended; intervals_too_narrow = too often
  missed (the model is overconfident); intervals_too_wide = intervals were
  wider than needed. The *_nominal fields give the intended share.
- trend (horizons): degrades_with_horizon = longer-range forecasts are clearly
  worse; stable = no clear difference.
- sensitivity_status: share of real outbreaks that triggered an alert.
  high / moderate / low; too_few_outbreaks = too few outbreaks to judge;
  unknown = no outbreaks occurred in the test period.
- specificity_status: share of non-outbreak periods that correctly raised no alert.
  high / moderate / low; too_few_non_outbreaks = too few to judge;
  unknown = no non-outbreak periods occurred in the test period.
- An outbreak means observed cases above a threshold; an alert means the forecast
  gave at least exceedance_threshold probability of exceeding it.
- counts: tp = outbreaks that had an alert (caught); fn = outbreaks without an
  alert (missed); fp = alerts without an outbreak (false alarms); tn = no outbreak
  and no alert. n_outbreaks = tp + fn; n_non_outbreaks = tn + fp; n_alerts = tp + fp.
  n_evaluated is the number of (location, period) cases that were checked.
- alert_policy: how the outbreak threshold was set. strategy = the method;
  quantile = the share of past values the threshold sits above; baseline_years_*
  = how many past years the threshold is based on; source = where the policy
  comes from.
- caveats: backtest_only; thresholds_unvalidated (the bands behind labels such as
  low_error or high are provisional and not yet validated by experts, so treat the
  labels as indicative); short_baseline (fewer baseline years than requested, so
  the threshold is unstable); no_outbreaks / few_outbreaks;
  no_non_outbreaks / few_non_outbreaks; small_evaluation_sample; few_splits;
  accuracy_unclassified (accuracy could not be rated, so make no claim about it);
  model_version_unknown."""

OUTPUT_SCHEMA_HEADER = "Return exactly this JSON structure:"
