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
- The evaluation is a backtest: it describes past performance, not future signals.
- Write signal and signal policy, never "alert" in any form, even where a field
  name contains the word. Write the model, never "system", for what made the
  forecasts.
- A signal is raised by the forecast, not by the outbreak. Write "an outbreak that
  a signal was raised for", never "an outbreak that raised a signal".
- Do not give medical or policy instructions. Describe what the model can and
  cannot be trusted for."""

# Not for the decision maker: code states the signal policy for that audience
# (POLICY_STATED_BY_CODE in chap_llm/facts/evaluation/caveats.py).
POLICY_RULE = """\
- Always state the threshold strategy used for outbreaks and signals: name the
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
- coverage_10_90 is about the 80% band (10th-90th percentile of the forecast);
  coverage_25_75 is about the 50% band (25th-75th percentile). Name each band on its own; never say "the bands" or "the
  intervals" for both unless both have the same class.
  coverage_*_class: well_calibrated = the band held the reported value about as
  often as intended; intervals_too_narrow = the band missed the reported value too
  often (the model is overconfident); intervals_too_wide = the band was wider than
  needed. The *_nominal fields give the intended share. The *_percent fields give
  the same shares as percentages, already computed: to write a share as a
  percentage, copy the *_percent value (coverage_10_90_percent 83.3 is "83.3%");
  never convert a share yourself.
- trend (horizons): degrades_with_horizon = longer-range forecasts are clearly
  worse; stable = no clear difference.
- An outbreak is an event where the reported cases in a place go above the
  outbreak threshold for that place and time. It is decided from the reported
  cases alone. A signal is raised by the forecast for a place and period when the
  forecast gives at least exceedance_threshold chance that the cases go above the
  threshold. A signal comes from the forecast, an outbreak from the reported cases,
  and one can occur without the other.
- sensitivity_status: the share of outbreaks that a signal was raised for.
  high / moderate / low; too_few_outbreaks = too few outbreaks to judge;
  unknown = no outbreaks occurred in the test period.
- specificity_status: of the places and periods without an outbreak, the share
  that no signal was raised for. high / moderate / low; too_few_non_outbreaks =
  too few to judge; unknown = every place and period in the test had an outbreak.
  sensitivity_percent and specificity_percent, when given, are the same shares as
  percentages, already computed: copy them, never convert a share yourself.
- counts: tp = outbreaks a signal was raised for (caught); fn = outbreaks no
  signal was raised for (missed outbreaks); fp = signals where no outbreak
  happened (false alarms); tn = no outbreak and no signal. n_outbreaks = tp + fn;
  n_non_outbreaks = tn + fp; n_alerts = tp + fp is the number of signals.
  n_evaluated is the number of (location, period) cases that were checked.
- alert_policy is the signal policy: how the outbreak threshold was set.
  strategy = the method; quantile = the share of past values the threshold sits
  above; baseline_years_* = how many years of past data the threshold is based on
  (this has nothing to do with a baseline model); source = where the policy comes
  from (local_default = a default; chosen = the policy the user chose).
- baseline_comparison (only when given): whether the model forecasts better than a
  simple baseline model (baseline_model, which follows a simple rule from past
  cases only) on the same data. status: better_than_baseline / same_as_baseline /
  worse_than_baseline / unknown. difference_percent = how much better or worse, as
  a percentage (always positive: status says which way). This is the answer to
  "Does it beat a simple baseline?" that the reader sees next to your text.
  error_level measures something else: the error against the range of reported
  cases. Both can be true at once: a low error and worse than the baseline means
  the forecasts are close, but the simple rule is closer. When both are given,
  state both, and never use one to deny the other. A model that does not beat its
  baseline adds little: say so plainly, without calling the model bad overall.
- caveats: backtest_only; thresholds_unvalidated (the cut-offs behind labels such as
  low_error or high are provisional and not yet validated by experts, so treat the
  labels as indicative); short_baseline (fewer years of past data than requested,
  so the threshold is less reliable); no_outbreaks / few_outbreaks;
  no_non_outbreaks / few_non_outbreaks; small_evaluation_sample; few_splits;
  accuracy_unclassified (accuracy could not be rated, so make no claim about it);
  model_version_unknown."""

OUTPUT_SCHEMA_HEADER = "Return exactly this JSON structure:"
