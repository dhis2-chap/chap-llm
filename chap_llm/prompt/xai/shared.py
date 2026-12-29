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
  copied exactly as written in the facts. Name every main driver, in the order
  given. Never name an input that is not in the facts.
- Give each main driver the direction in the facts: "up" means it pushed this
  forecast up, "down" means it pushed this forecast down. Never reverse a direction,
  and never give a direction to any other input.
- A direction compares this forecast with the forecast the model would give with
  typical values for that input at this place: "up" means the input's actual values
  pushed the forecast above that. It does not mean that more of the input gives more
  cases.
- The direction is about this forecast, not about the input. Do not say whether the
  input itself was high or low, and do not turn it into a general rule (never "more
  rain means fewer cases"). Never put a level word such as higher, lower, more, less,
  warmer or wetter before an input: name it exactly as in main_drivers.
- Do not say whether the forecast is an increase or a decrease: the directions are
  about each input's effect on this forecast, not about the forecast's level.
- Never state or compare how large an effect was, apart from this: the main drivers
  are listed with the largest effect first, so you may say the first one mattered
  most. Never write a weight, a coefficient or a score for an input.
- This explanation shows what the model relied on for this one forecast. It does not
  show what causes outbreaks or cases. Say this in one sentence, for example "This
  shows what the model relied on, not what causes outbreaks." Never write that an
  input causes, leads to or is responsible for outbreaks or cases, and do not use
  "because of" or "due to" for an input.
- If main_drivers is an empty list, say that the explanation could not show that any
  input clearly drove this forecast: none carried a clear share of the effect with a
  direction that held up over the runs. Name no driver and give no direction.
- If main_drivers is null, nothing was judged (too few runs or too few parts; the
  caveats say which): say that the explanation cannot say which inputs mattered most.
  Name no driver and give no direction, and do not say that the runs agreed. Do not
  say that the model relied on no input, or on several inputs.
- A count (n_unreliable_inputs, n_unreliable) that is null means not judged, never
  zero or none: do not mention inputs without a reliable effect at all.
- Call the explanation partial only when surrogate_fit.status is weak, never for
  another reason. A good fit is not a verdict on the explanation: never call the
  explanation reliable, trustworthy, accurate, full or complete, whatever the fit. If
  the fit is good and you mention it, say only what it means: the simple summary
  closely matched what the model did around this forecast.
- declared_by_model null means it is not known whether the model uses that input:
  do not say that the model uses it or that it does not.
- Refer to the location only by the name given in the facts.
- The codes in "caveats" are turned into fixed sentences by code and added to your
  reply separately. Do not write a "caveats" field, and do not say anything that
  contradicts them.
- Write plain, full sentences. Never copy field names, codes or names with
  underscores (such as main_drivers, n_unreliable_inputs or weak_surrogate_fit) into the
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
- main_drivers: the inputs that carried a clear share of the effect on this forecast
  and whose direction held up over the runs (the same in every run), listed with the
  largest effect first. name is the input in plain words; for past data it gives the
  period that part of the history covers. direction "up" = it pushed this forecast
  up; "down" = it pushed it down. The same input can appear more than once, each time
  for a different period. declared_by_model true = the model lists this input among
  its inputs; false = it does not, so say that this driver should be treated with
  caution; null = not known (the model lists no inputs, or this is the model's own
  case history, which models do not list). An empty list = judged, and no input
  qualified; null = not judged.
- n_unreliable_inputs: how many inputs had no reliable effect at all: none of their
  parts or periods is a main driver. Give them no direction. null = not judged.
- surrogate_fit: how closely a simple straight-line summary matched what the model
  did around this forecast. status "good" = closely; "weak" = only partly, so the
  explanation is partial: the model also reacts to combinations of inputs that a
  straight-line summary cannot show. The main drivers still stand: their direction
  held up over the runs.
- caveats: single_forecast (this explains one forecast, for one place and one
  horizon, not the model in general); single_run (the explanation was run only once,
  so no main driver is named); too_few_runs (it was run too few times to name a main
  driver); too_few_features (it has too few parts to name a main driver); not_causal (what the model relied on, not what
  causes outbreaks); thresholds_unvalidated (the rules that pick main drivers and
  judge the fit are provisional); unreliable_inputs (some inputs, or periods of an input, had no reliable effect);
  no_main_driver (the explanation could not show that any input clearly drove the
  forecast); weak_surrogate_fit (the explanation is
  partial); unused_inputs_weighted (an input not listed among the model's inputs
  came out as a main driver, so the explanation is less trustworthy);
  declared_inputs_not_explained (an input the model uses was not covered by the
  explanation)."""

# Only the epidemiologist's facts have these fields.
EPIDEMIOLOGIST_GLOSSARY = """\
- n_unreliable: how many inputs, or periods of an input's history, are not main
  drivers: their share of the effect was small, or their direction did not hold up
  over the runs. Each period counts separately. null = not judged.
- unreliable_features: their names. Give none of them a direction.
- surrogate_fit.r2: the median R² of the straight-line summary (the LIME surrogate)
  over the runs. Code has already judged it (surrogate_fit.status); do not state a
  cut-off."""

OUTPUT_SCHEMA_HEADER = "Return exactly this JSON structure:"
