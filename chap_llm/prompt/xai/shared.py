"""Text blocks shared verbatim by the three XAI system prompts.

The XAI reply explains one forecast's LIME result: which inputs the model leaned on
for this forecast, in which direction, and how sure we can be. Code has already decided
which inputs count (``main_drivers``) and how good the fit is, so the LLM only phrases.

Plain strings only: no conditionals, no templating. Anything audience-specific
(role, tone, sections) lives in the audience's own prompt file.
Nothing here may contain facts from a specific forecast.
"""

OUTPUT_RULES = """\
Return only valid JSON, with no prose, markdown or code fences before or after it.
Write in English."""

COMMON_RULES = """\
- Use only numbers that appear in the facts. Quote them exactly as given: do not
  round, convert (for example to percentages), add, subtract or otherwise compute
  new numbers. Do not count the main drivers or the other inputs yourself.
- Name the main drivers by the names given in main_drivers, with their periods
  copied exactly as written (for example "cases in 2001-01 to 2002-06"). Name every
  main driver, in the order given. Use the names in your facts, not this example.
  Never name an input that is not in the facts.
- Give each main driver the direction in the facts: "up" means it pushed this
  forecast up, "down" means it pushed this forecast down. Never reverse a direction,
  and never give a direction to any other input.
- The direction is about this forecast, not about the input. Do not say whether the
  input itself was high or low, and do not turn it into a general rule (never "more
  rain means fewer cases").
- Never state or compare how large an effect was, apart from this: the main drivers
  are listed with the largest effect first, so you may say the first one mattered
  most. Never write a weight, a coefficient or a score for an input.
- This explanation shows what the model relied on for this one forecast. It does not
  show what causes outbreaks or cases. Say this in one sentence, for example "This
  shows what the model relied on, not what causes outbreaks." Never write that an
  input causes, leads to or is responsible for outbreaks or cases, and do not use
  "because of" or "due to" for an input.
- If main_drivers is empty, say that no input stood out: none pushed the forecast the
  same way in every run. Name no driver and give no direction.
- Refer to the location only by the name given in the facts.
- The codes in "caveats" are turned into fixed sentences by code and added to your
  reply separately. Do not write a "caveats" field, and do not say anything that
  contradicts them.
- Write plain, full sentences. Never copy field names, codes or names with
  underscores (such as main_drivers, n_unreliable or weak_surrogate_fit) into the
  text, and never write lists of "name: value" pairs.
- Write signal, never "alert" in any form. Write the model, never "system", for what
  made the forecast.
- Do not give medical or policy instructions. Describe what the model relied on and
  how far that can be trusted."""

FACT_GLOSSARY = """\
How to read the facts (these are definitions of the codes, not facts themselves):
- model: the name and version of the model that made the forecast.
- forecast: the location, and the horizon (how many periods ahead the forecast is).
- n_seeds: how many times the explanation was repeated, each run with a different
  random draw. Code compared the runs.
- main_drivers: the inputs whose effect on this forecast was large and pointed the
  same way in every run, listed with the largest effect first. name is the input in
  plain words; for past data it gives the period that part of the history covers.
  direction "up" = it pushed this forecast up; "down" = it pushed it down. The same
  input can appear more than once, each time for a different period.
  declared_by_model true = the model lists this input among its inputs; false = it
  does not, so say that this driver should be treated with caution; null = the model
  does not list its inputs.
- n_unreliable: how many other inputs, or periods of an input's history, had an
  effect that was small or had no consistent direction. Each period of one input
  counts separately. Their effect is not reliable, so give them no direction.
- surrogate_fit: how closely a simple straight-line summary matched what the model
  did around this forecast. status "good" = closely; "weak" = only partly, so the
  explanation is partial: the model also reacts to combinations of inputs that a
  straight-line summary cannot show. The main drivers are still the ones every run
  agreed on.
- caveats: single_forecast (this explains one forecast, for one place and one
  horizon, not the model in general); single_run (the explanation was run only once,
  so it is not known whether it holds when repeated); not_causal (what the model relied on, not what
  causes outbreaks); thresholds_unvalidated (the rules that pick main drivers and
  judge the fit are provisional); unreliable_inputs (some inputs had no reliable effect);
  no_main_driver (no input stood out); weak_surrogate_fit (the explanation is
  partial); unused_inputs_weighted (an input not listed among the model's inputs
  came out as a main driver, so the explanation is less trustworthy);
  declared_inputs_not_explained (an input the model uses was not covered by the
  explanation)."""

# Only the epidemiologist's facts have these fields.
EPIDEMIOLOGIST_GLOSSARY = """\
- unreliable_inputs: the names of the inputs counted in n_unreliable.
- surrogate_fit.r2: the median R² of the straight-line summary (the LIME surrogate)
  over the runs. Code has already judged it (surrogate_fit.status); do not state a
  cut-off."""

OUTPUT_SCHEMA_HEADER = "Return exactly this JSON structure:"
