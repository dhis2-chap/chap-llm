# ARCHITECTURE.md

LLM-based building blocks that explain Chap ML results to different audiences.

## Design order

We define the contract before building the adapter. The contract is the stable interface the rest of the system depends on. Adapters (CLI now, REST API later) only fill it.

```mermaid
flowchart LR
    S1([1. Inspect Chap output\nmetrics.csv, .nc structure,\nchap-core functions])
    S2[/2. Design contract\nPydantic models per result type/]
    S3[3. Build adapter\nfills the contract]
    S4[4. Facts layer, prompts,\nLLM client, output check]
    S5{{5. Eval harness\ntests the pipeline}}

    S1 --> S2 --> S3 --> S4 --> S5
    S2 -.hand-made test objects.-> S4
```

## Runtime data flow

```mermaid
flowchart LR
    Input([Chap output\n.nc / API / LIME])
    B[Adapter\nreads Chap output\ncalls chap-core APIs]
    A[/Contract\nPydantic objects/]
    C[Facts layer\nclassifies in code\nfilters by audience]
    D[Prompt builder\naudience profile\n+ selected facts]
    E[LLM client\nprovider-agnostic]
    F[Output check\nnumbers match facts\nfallback on failure]
    G([ExplanationResponse\ntext + chart_data\n+ source_facts])
    H{{Eval harness\noffline: deterministic checks,\nLLM-as-judge, human calibration}}

    Input --> B --> A --> C --> D --> E --> F --> G
    H -.tests.-> C
    H -.tests.-> G
```

| Layer        | Responsibility                                                                   | Must NOT                       |
| ------------ | -------------------------------------------------------------------------------- | ------------------------------ |
| Adapter      | Read Chap output, call Chap's own code, fill the contract                        | Interpret results, call an LLM |
| Contract     | Pydantic models: the only format the rest of the system knows                    | Contain prose                  |
| Facts layer  | Turn numbers into facts in code ("underestimates", "too few outbreaks to judge") | Call an LLM                    |
| Prompt       | Audience profile + template + selected facts                                     | Compute anything               |
| LLM client   | Provider-agnostic call, returns the model's reply as a string (JSON text, not parsed here) | Be tied to one vendor, parse or check the reply |
| Output check | Verify numbers and signal status in the text match the input; fallback           |                                |
| Eval harness | Deterministic checks → LLM-as-judge with rubric → human calibration            |                                |

## Principles

1. **Code computes, the LLM phrases.** The LLM only receives finished facts.
2. **One contract, audience as a parameter.** Adaptation happens in the facts layer and prompt, not in separate contracts.
3. **One adapter per data source**, with one function per result type and shared helpers.
4. **Reuse chap-core.** Metrics, thresholds and scoring come from Chap's own functions.
5. **Build one vertical slice first** (evaluation end to end) before adding signals and XAI.
6. **Honesty about uncertainty**, including uncertainty in the threshold itself.
7. **chap_llm returns JSON, frontend renders.** No PNG or HTML generated here.

## Audiences

Audience is a parameter passed by the caller — never inferred automatically.

| Value                       | Reader                                                | Focus                                                            |
| --------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------- |
| `epidemiologist`          | Technical — understands CRPS, sensitivity, baselines | Full metric detail, caveats, methodology                         |
| `district_health_officer` | Operational — acts on signals                        | Whether the model can be trusted for decisions, what signals mean |
| `decision_maker`          | Strategic — allocates resources                      | High-level reliability, what the model does and doesn't know     |

The facts layer filters which facts are included per audience. The prompt template sets tone and detail level.

## Response contract

Every LLM endpoint returns an `ExplanationResponse` (`chap_llm/contracts/response.py`; the model exists, nothing builds it yet):

```python
class ExplanationResponse(BaseModel):
    schema_version: Literal["0.1"]  # 0.1: caveats are a list of {code, text} written by code
    audience: Audience             # contracts/audience.py
    result_type: ResultType        # contracts/result_type.py: "evaluation", "xai" or "signal"
    explanation: dict              # structured JSON produced by the LLM (see Prompt section)
    chart_data: Optional[dict]     # structured JSON for the frontend to render
    source_facts: dict             # the facts dict passed to the LLM — for audit and output check
```

`explanation` is a structured JSON dict: `summary` and `sections` produced by the LLM following the schema defined in the system prompt (see `## Prompt` below), and `caveats` written by code, as a list of `{code, text}` (see "Caveats" below). `source_facts` is the classified facts dict the prompt injected — returned for audit and so the output check can verify numbers match.

## Sequence: evaluation explanation request

```mermaid
sequenceDiagram
    actor Caller as Caller\n(CLI / Modeling App)
    participant A as Adapter\nload_evaluation()
    participant CC as chap-core\n(calculate_metrics etc.)
    participant F as Facts layer
    participant L as LLM client
    participant OC as Output check

    Caller->>A: nc_path, audience
    A->>CC: Evaluation.from_file(), calculate_metrics(),\nlabel_cells(), binary_confusion()
    CC-->>A: raw metric values
    A-->>F: EvaluationResult (Pydantic)
    F->>F: classify metrics, filter by audience
    F-->>L: source_facts dict + prompt
    L-->>OC: explanation (JSON dict)
    OC->>OC: verify numbers in JSON match source_facts
    OC-->>Caller: ExplanationResponse\n(explanation JSON + chart_data + source_facts)
```

## Adapter

```
chap_llm/adapter/
    evaluation.py    load_evaluation(nc_path, baseline=, signal_level=) → EvaluationResult    done
    signal.py        load_signal(nc_path, …)   → SignalResult        done (see "Signals"); load_signals(...) judges many forecasts at once
    xai.py           load_xai(results_dir, …)  → LimeResult          done (see "XAI (LIME)")
                     segment_periods(dataset, location, inputs, settings) → per-input spans
```

Both a CLI adapter (reads `.nc` files) and an API adapter (reads live `AlertPolicy` from chap-core REST API) share the same contracts. API adapter is deferred until the CLI slice works end to end.

`load_evaluation()` steps: open and validate the `.nc` file → `calculate_metrics()` (global, per location, per horizon) → thresholds and signals via `label_cells()` / `score()` with an in-memory `SignalLevel` (the chosen one, or the local default) → optionally the comparison with a baseline model's evaluation of the same data (chap-core's `Metric.get_comparison`, the skill ratio on CRPS) → metadata → contract.

**Baseline comparison and chosen policy (for the decision support setup):** the Modeling App shows "Does it beat a simple baseline?" and the signal policy the user chose next to the explanation. `load_evaluation(nc, baseline=<baseline .nc>, signal_level=<SignalLevel>)` puts both in the contract; the facts get `baseline_comparison` (`baseline_model`, `status` better/same/worse than baseline or unknown, as chap-blocks' `baselineCheckStatus`; `difference_percent` for the epidemiologist and district health officer; `metric` and `skill_ratio` for the epidemiologist), only when a baseline was given. The prompt says that a low error and worse than the baseline can both hold and must both be stated; the check step `baseline` rejects a comparison that disagrees with the status, or one without a baseline in the facts. Only percentile signal levels so far.

Chap imports used:

```python
from chap_core.assessment.evaluation import Evaluation
from chap_core.assessment.metrics import available_metrics, calculate_metrics
from chap_core.assessment.outbreak_metrics.scoring import label_cells, score, binary_confusion
from chap_core.database.signal_tables import SignalLevel
from chap_core.assessment.thresholds.params import PercentileParams
from chap_core.assessment.thresholds.percentile import filter_to_baseline
```

## Prompt

```
chap_llm/prompt/
    builder.py                      build_prompt(facts, audience, *, result_type="evaluation") → (system_prompt, user_prompt)
    evaluation/
        epidemiologist.py           SYSTEM_PROMPT for epidemiologist audience
        district_health_officer.py  SYSTEM_PROMPT for district health officer audience
        decision_maker.py           SYSTEM_PROMPT for decision maker audience
        shared.py                   rules/glossary/output-rule text identical across audiences (no conditionals)
```

Three separate system prompt files — one per audience. Audiences differ enough in tone, detail level, and output structure that shared templates with conditionals would be harder to read and maintain.

`builder.py` keeps a registry keyed by `(result_type, audience)`. A result type with no entry raises `NotImplementedError`. The section headings each reply must have are in `SECTION_HEADINGS` in `contracts/audience.py`, keyed by result type, then audience. Only evaluation has headings so far.

### System prompt vs user prompt

| Part          | Contains                                                                                                            | Must NOT contain               |
| ------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| System prompt | Role definition, output schema, rules (never invent numbers, never name a location that is not in `source_facts`) | Any facts from this evaluation |
| User prompt   | The `source_facts` dict for this specific evaluation, injected as structured text                                 | Instructions or rules          |

### Output format

The LLM returns a JSON dict. The schema is defined in the system prompt via a JSON template — not via `response_format: { type: "json_object" }` (vendor-specific, not supported by all local LLMs). Instead, the system prompt instructs: "return only valid JSON, no prose before or after".

```json
{
  "summary": "One or two plain sentences. Always present for all audiences.",
  "sections": [
    { "heading": "Accuracy", "body": "..." },
    { "heading": "Outbreak detection", "body": "..." }
  ]
}
```

The reply has no `caveats` field. Code writes the caveats (see "Caveats" below), so the LLM cannot drop or reword one.

`sections` is audience-dependent:

- `epidemiologist` — Accuracy, Calibration, Band coverage, Outbreak detection
- `district_health_officer` — Signal reliability, Limitations
- `decision_maker` — `sections` is empty; only `summary` is used

### Caveats

Caveats are written by code, not by the LLM (decision 2026-12-07). The facts layer lists the codes that apply (`facts["caveats"]`, for example `short_baseline`). `chap_llm.facts.caveats.build_caveats(codes, audience, facts, *, result_type="evaluation")` turns each code into one fixed sentence in the audience's wording. Each result type's caveats module reads what else it needs from `facts` (for evaluation, the signal policy), so the shared code knows no result type's fields. `check_reply` attaches them to the result when the reply is ok.

```json
"caveats": [
  { "code": "backtest_only", "text": "This is a backtest of past performance, not an assessment of live signals." }
]
```

- The same code and audience always give the same text. An empty list means no caveats apply.
- The decision maker reply is a two-sentence summary, so code also writes how outbreaks were defined as its first caveat (code `alert_policy`, with the baseline years from the facts), and the output check does not ask the reply to state it. This sentence is computed, so it is not in `CAVEAT_TEXTS`, and it replaces `short_baseline` for that audience.
- A code whose sentence tells something the LLM must not know goes in `facts["caveats_code_only"]` instead (first used for signals: `zero_threshold`). The reader gets its sentence, but `facts_for_llm` leaves the key out of the prompt. Anything else that sends facts to an LLM, such as the eval judge, must call `facts_for_llm` too.
- Every code the facts layer can emit needs a sentence for every audience. A test enforces it.
- The sentences for each result type are in their own module (`facts/evaluation/caveats.py`, `facts/xai/caveats.py`), registered in `CAVEAT_MODULES` in `facts/caveats.py`.
- This replaces the earlier `caveats` string written by the LLM and the output check step that looked for words about each code. The shape of `caveats` changed from a string to a list, so `ExplanationResponse` starts at `schema_version` 0.1.

### Rules enforced in the system prompt (and re-checked by the output check)

- Never mention a number that is not in `source_facts`.
- Never name a location that is not in `source_facts`.
- Never explain what CRPS is to a decision maker.
- If a metric is marked `unknown` or `too_few_outbreaks`, say so — do not omit or invent.

## Output check

```
chap_llm/check/
    checker.py            check_reply(reply, audience, facts, *, result_type="evaluation") → CheckResult
    parse.py              parse_reply(reply, audience, *, result_type="evaluation") → CheckResult: valid JSON, right headings
    schema.py             explanation_json_schema(audience, *, result_type="evaluation"): the reply schema for the LLM server
    statuses.py, names.py steps that work for any result type: status words and place names
    evaluation/
        steps.py          the evaluation steps: numbers, counts, statuses, names, policy, baseline
        numbers.py, counts.py, policy.py   steps that read evaluation fields (bands, outbreak counts, signal policy)
    xai/, signal/         the steps of the other result types, each with its own steps.py
```

`check_reply` parses the reply first. If that passes, it runs the check steps for the result type, chosen in a small registry in `checker.py`, and reports every problem at once. When the reply is ok, it attaches the caveats written by code.

## How Chap defines things (verified in chap-core v2.7.0.dev0)

- `.nc` contents: `forecast` [location × time_period × horizon_distance × sample], `observed` [location × time_period], `historical_observed`
- **Outbreak** = observed cases > threshold. Threshold: 75th percentile of same month over baseline window (default).
- **Exceeds** = share of forecast samples above the threshold (a probability).
- **Signal** = exceeds ≥ `alarm_threshold` (0.5 default; `exceedance_threshold` in chap-llm's contract, and in chap-core before v2.10.0).
- **Short baseline:** `filter_to_baseline()` uses whatever years are available; silently truncates.
- **`ratio_above_truth`** = share of samples above the observed value. 0.5 = unbiased.
- **`crps_norm`** = CRPS / (max − min) of all observed values in the dataset. Not comparable per location.
- `metrics.csv` from `chap export-metrics` aggregates all locations and horizons; not used by the adapter.

## Terminology

The team's terms have one source: `terminology.yaml` in [dhis2-chap/user-stories](https://github.com/dhis2-chap/user-stories). chap-core keeps a synced copy (`chap_core.terminology`, updated by a daily sync pull request in chap-core), and chap-llm reads that copy. chap-llm never syncs the file itself. To change or add a term, open a pull request to user-stories.

- **What the reader sees uses the terms.** Prompts, the glossary for the LLM and the caveat sentences say "signal" and "signal policy" (not alert), "the model" (not the system), "the 80% band" and "the 50% band" (not 10-90 and 25-75), and "years of past data" (baseline means a baseline model).
- **Some field names still say alert** (`alert_policy`, `n_alerts`, `exceedance_threshold`), from before chap-core renamed them in v2.10.0 (CLIM-1560). Renaming them changes the prompts, so it waits for a planned new eval baseline.
- **`chap_llm/facts/<result type>/terms.py`** (`facts/evaluation/terms.py`, `facts/xai/terms.py`) maps every field in the facts and every caveat code to a term id, or to `None` when no team term applies. `facts/terms.py` collects these modules in `TERM_MODULES`. `tests/facts/test_terms.py` checks, for every registered result type, that every field and code has an entry, that every id is in `chap_core.terminology`, and that the prompts and caveat sentences use the terms and never a name the terms avoid.
- Ids merged in user-stories but not yet synced to chap-core wait in `WAITING_FOR_CHAP_CORE_SYNC`. A test fails once they arrive, so the list is emptied.

## Parallel work

Evaluation, XAI and signals can be built at the same time, each by its own person or agent.

- A new result type is added as new files only. A layer with one file per result type stays flat; a layer with several gets a folder per type. Shared code (registries, parsing, steps that work for any result type) stays at the layer root.
- A lane owns `contracts/<type>.py`, `adapter/<type>.py`, `facts/<type>/` (facts, `terms.py`, `caveats.py`), `prompt/<type>/`, `check/<type>/`, and the same folders under `tests/`.
- It adds one registry entry in each shared file: `SECTION_HEADINGS` (`contracts/audience.py`), the prompt registry (`prompt/builder.py`), the check steps (`check/checker.py`), `CAVEAT_MODULES` (`facts/caveats.py`), `TERM_MODULES` (`facts/terms.py`) and `SAMPLE_FACTS` (`tests/facts/test_terms.py`).
- The contract and a hand-made factory for it are agreed first. The other files are built against them.
- Each lane owns its files. A change to a shared file is agreed first.

## XAI (LIME)

Explains one forecast (one trained model, one location, one horizon) from chap-core's LIME `explain()`. Agreed 2026-12-21 after a 5-seed run on `minimalist_example_uv` (FINDINGS §22).

**Contract** (`contracts/xai.py`, factory `tests/factories_xai.py`): `LimeResult` holds the numbers only. Per seed, a `LimeRun` with each feature's coefficient, the surrogate R², the effective N and the faithfulness metrics (`Optional`). Also the model, the location, the horizon, the LIME settings, `features_used_by_model` (`None` when the model does not declare its inputs) and `target` (the column the model forecasts, from the template; `None` if unknown). The facts layer uses `target` to tell the model's own case history apart from other inputs (see `declared_by_model` below). The contract rejects a feature repeated in one run, a feature name that does not match its parts, the same feature name with different parts in different seeds, a future feature beyond the horizon, a coefficient or R² that is NaN or infinite, an R² above 1, an effective N of 0 or below or above the number of perturbations, settings below 1, an empty or repeating `features_used_by_model`, a `features_used_by_model` without `target` (else the case history would be taken for an input the model does not use), a blank `target` or one that names no input of the explanation (`load_xai` treats a seed-file target that names no input as unknown, with a warning: chap-core's LIME always explains `disease_cases`, whatever the template's target), and segment periods that do not match each input's lags, mix period formats or are out of lag order; it sorts each run's weights by |coefficient|, largest first. A declared input with no weight is allowed (LIME may leave one out); the facts layer flags it (`declared_inputs_not_explained`).

- A coefficient's sign is the direction (+ pushes the forecast up). Its size is on a log scale (the surrogate is fitted to `log1p` of the forecast), so no explanation states it.
- `<input>_lag_<k>` is time segment k of that input's history; `lag_0` is the most recent. Each weight also carries its parts: `input` (the data column), `lag`, and `future_step`. A future input that changes over the horizon gets one feature per forecast period, `<input>_fut_<i>` (horizon > 1 only; the contract rejects `_fut_` at horizon 1, and an input that is both whole and split). The adapter fills the parts with chap-core's own name parser (`explainability/plot.py::parse_coefficients`, which splits both `_lag_` and `_fut_`); chap-llm does not parse names itself. `features_used_by_model` uses the `input` form, so `disease_cases_lag_3` belongs to the declared input `disease_cases`. `segment_periods` gives, per input, each segment's first and last time period (filled by the adapter from chap-core's per-input segment indices), so the facts can say how recent "recent" is. It is per input because chap-core's data-driven segmenters (matrix profile, SAX, NN) cut each input's history differently; with `uniform` every input gets the same spans. Segments are long, and the most recent one also takes the months left over: with 10 segments over 156 months, `lag_0` is the last 21 months (2009-04 to 2010-12 in the large Laos data), not last month.
- LIME takes minutes per forecast, so the adapter reads results Chap has already computed. chap-llm does not train models or run LIME during a request. `load_xai` reads a folder of per-seed result files (as `scripts/run_lime.py` writes them, an offline tool) and checks that the seeds agree. Segment periods come from the files, or else from `dataset` with chap-core's `UniformSegmentation`; for chap-core's data-driven segmenters they stay `None` (computing them would copy chap-core internals). `features_used_by_model` is passed by the caller (with `target`): chap's model config does not say whether a model reads past cases, so it cannot be read reliably.

**Main drivers (facts layer).** LIME draws random perturbations, so a single run can rank minor features by chance, and inputs the model does not use can still get weight. The rule runs per feature, not per input: each history segment of an input (`disease_cases_lag_0`, `disease_cases_lag_7`) is judged on its own, because when it happened matters (in the Simple Multistep run, recent cases drive the forecast; older segments do not). So the same input can appear more than once, each time with its own period, and even in both directions.

The rule answers two questions separately: how big a feature is (a convention, so one number) and how sure we are (a standard test over the seeds). No library decides which LIME features "stand out"; the field either shows a fixed top K or tests reliability over repeated runs (S-LIME, Goldwasser & Hooker 2024, BayesLIME; FINDINGS §22). A feature is a main driver when:

1. Share: it carries at least 10% of the total weight (its mean |coefficient| over the seeds divided by the sum over all features).
2. Direction: its sign is the same in every seed (a coefficient of exactly 0 breaks it), and a two-sided one-sample t-test of its coefficients against 0 is below 0.05, each feature on its own. An adjustment over the features of step 1 broke R5 (one driver's growth pushed another below the share and changed the group); one over every feature with weight keeps R1-R8 but, with 5 seeds, drops recent cases in the Simple Multistep runs (up in every seed, p = 0.03), so it is left to the expert group.

Main drivers are listed by mean |coefficient|, largest first. Every other feature with weight is "not reliable" (a feature that is 0 in every seed is not: LIME gave it nothing, and `declared_inputs_not_explained` covers a declared one). Nothing is judged with fewer than 5 features with weight (a feature that is 0 in every seed does not count; caveat `too_few_features`) or fewer than 3 seeds (caveat `single_run` for one seed, `too_few_runs` for two: with one degree of freedom even a dominant feature fails the test unless its two values nearly match); then the counts and the list are `None`. Real runs have 10 or more features, since the history alone is split into `granularity` segments.

Properties the rule must keep, tested on generated results in `tests/facts/xai/test_main_driver_properties.py` (agreed 2026-12-23): R1 equal features are treated alike; R2 no skipping (a feature with a driver's coefficients times a factor of 1 or more is a driver too); R3 names and order do not matter; R4 scale does not matter; R5 making a driver larger keeps it a driver; R6 adding a feature with weight 0 changes nothing, in the whole facts (it does not count towards the minimum, nor as "not reliable"); R7 a driver keeps its sign in every seed; R8 too few features or seeds are not judged. The previous rule (3 times the median of the rest) broke R1, R2, R3 and R6.

Known limits, by design: with few features, equal ones each carry a large share and are all named (5 equal features: all 5); many similar large features dilute each share, so the smaller ones fall below 10% (13 equal features: none); a large feature whose sign flips still counts in the total; with 3 or 4 seeds the test is weak, so fewer features pass. In the three real runs the rule names the same drivers as the previous one.

The 10% share, the test level 0.05 and whether to adjust it, the minimums of 5 features and 3 seeds, and the R² cut-off 0.5 for a weak fit (below) are provisional and wait for the expert group (`TODO(expert group)` in `facts/xai/_thresholds.py`). In the runs, the median R² was 0.95 (minimalist) and 0.17 (Simple Multistep).

**Facts keys** (what `build_xai_facts(result, audience)` returns; the prompt and check lane builds against this list):

| Key | Content | Audiences |
| --- | --- | --- |
| `result_type` | `"xai"` | all |
| `audience` | the audience | all |
| `model` | `{name, version}` | all |
| `forecast` | `{location, horizon}` | all |
| `n_seeds` | number of runs | all |
| `main_drivers` | list of `{name, direction, declared_by_model}`, one per feature: `name` in plain words written by code, with the segment's period for a history segment ("cases in 2009-04 to 2010-12"; when the period is unknown, its place in time: "cases, most recent period", "cases, 2nd most recent period", so two segments never share a name; an input keeps its qualifier when another input shares its words, "mean temperature" next to "max temperature"; two inputs with the same words keep their column words, numbered if those collide too), `direction` `"up"` or `"down"`, `declared_by_model` whether the model lists the input: `None` when not known (it lists no inputs, or the input is its target and it does not list it: chap-core's template lists covariates only, so nobody records whether a model reads its own case history). May be empty (judged, none found); `None` with too few features or seeds (not judged) | all |
| `n_unreliable_inputs` | number of data inputs with no reliable effect at all: none of their parts (history periods, forecast periods) is a main driver. `None` with too few features or seeds | all |
| `n_unreliable` | number of names in `unreliable_features` (each feature that is not a main driver: an input, or a history or forecast period of one). `None` with too few features or seeds | epidemiologist |
| `unreliable_features` | their names, in plain words as in `name`. `None` with too few features or seeds | epidemiologist |
| `surrogate_fit` | `{status, r2}`: `r2` is the median surrogate R² over the seeds, rounded to 2 decimals; `status` is `"weak"` when it is below 0.5, else `"good"`; `r2` only for the epidemiologist | all |
| `caveats` | caveat codes, below | all |

The LLM never sees chap-core's raw feature names or a coefficient.

Caveat codes (sentences per audience in `facts/xai/caveats.py`): `single_forecast` (always), `not_causal` (always: the model's reliance, not a cause of outbreaks; the prompts also ask the reply to say it; the check does not require it, since this caveat says it. The same holds for the run count, a weak fit and no main driver: the check only rejects a reply that contradicts them, and never one that words them in a way it cannot read), `thresholds_unvalidated` (while `facts/xai/_thresholds.py` has `THRESHOLDS_VALIDATED = False`, as for the evaluation bands), `single_run` (one seed only: the direction cannot be tested, so no main driver is named), `too_few_runs` (more than one seed but fewer than 3: the same, the test is too weak), `too_few_features` (fewer than 5 features with weight: no main driver is named; like `single_run` and `too_few_runs`, it replaces `unreliable_inputs` and `no_main_driver`, since nothing was judged), `unreliable_inputs` (epidemiologist: when any feature is not a main driver; other audiences: when `n_unreliable_inputs` > 0), `no_main_driver` (when `main_drivers` is empty; the sentence says the explanation could not show a driver, not that the model has none), `weak_surrogate_fit` (when the fit is weak: main drivers are still named, because their direction holds over the seeds, but the caveat says the explanation is only partial, since the model also reacts to combinations of inputs a straight-line summary cannot show; the sentence does not mention main drivers, since there may be none), `unused_inputs_weighted` (when the model declares its inputs and one it does not list, matched by `input`, is a main driver; its unlisted target does not count, since that is not known; LIME gives every input some weight, so small weight on an unused input is normal and is not flagged), `declared_inputs_not_explained` (when the model declares an input that has no feature, or only zero weight, in the explanation). When the caller knows that the model reads its own case history, it lists the target in `features_used_by_model`; then the target counts as declared.

## Signals

Explains one forecast for one place and period: did it raise a signal, at which level, and how close was it? A forecast that raised no signal is explained too.

**Contract** (`contracts/signal.py`, factory `tests/factories_signal.py`): `SignalResult` holds the forecast (model, place, period, horizon, number of samples), where it comes from (`backtest` or `live`) and one `LevelResult` per level of the signal policy: the threshold rule (percentile, seasonal or C-SUM), the past years used, the most C-SUM could use, the threshold, the chance and the chance needed. `reached`, `level_reached` and `raised` follow chap-core's rule (`signal_service.raise_signals_for_prediction`). `raised` is `None` when no level has a threshold: not judged, which is not "no signal".

- **The threshold never goes to the LLM.** It is a number of cases, and can equal one past year's reported count (the 75th percentile of five values is the fourth of them). That a threshold is 0 is a case count too, so `zero_threshold` goes in `caveats_code_only`.
- **The outcome is not in the contract,** also for a backtest: the explanation must not know more than the forecast did.
- The first version reads backtest `.nc` files, using only the cases reported before the forecast was made. Live signals from the REST API come later and fill the same contract.
- **A backtest file does not hold all the history.** `chap eval` stores 6 years before the first forecast by default (`historical_context_years`), so a rule that looks further back (seasonal, or no number of years) can give another threshold than Chap; the adapter logs a warning. With a stride larger than the number of forecast periods, cases from between the forecasts are missing too; the adapter then refuses the later forecasts.

**Facts keys** (what `build_signal_facts(result, audience)` returns; the prompt and check are built against this list):

| Key | Content | Audiences |
| --- | --- | --- |
| `result_type`, `audience`, `model` | as for XAI | all |
| `forecast` | `{location, period, horizon}` | all |
| `signal` | `{raised, level}`: `raised` is `true`, `false` or `None` (not judged); `level` is the level's name, `None` without a signal or when the policy has one level | all |
| `chance` | `{level, percent, needed_percent, margin}` for the level the signal carries, or without a signal the judged level closest to being reached (a level "just" missed goes first, then the fewest percentage points missing). `margin` is `"clearly_reached"`, `"just_reached"`, `"just_below"` or `"clearly_below"`: "just" means close to the chance needed, see "Margin" below. `level` is that level's name when the policy has several, also without a signal, else `None`. The whole key is `None` when not judged | all |
| `levels` | every level as `{name, reached, percent, needed_percent, margin}`, only when the policy has more than one | epidemiologist |
| `threshold_rule` | `{strategy, percentile or std_multiplier, baseline_years_requested, baseline_years_used}` for the level in `chance`. When not judged: the rule of the only level, or `None` with several levels, since each has its own rule | all (`percentile` and `std_multiplier` only for the epidemiologist) |
| `caveats` | caveat codes, below, except `zero_threshold` | all |
| `caveats_code_only` | `["zero_threshold"]` when it applies, else `[]`. Never in the prompt: the LLM must not know it | all |

Percentages are whole numbers, unless rounding would hide which side of the limit the chance is on (50 of 101 samples is 49.5%, not 50%) or turn a chance into 0% or 100% (996 of 1000 samples is 99.6%); then they have one decimal, or more if one is not enough.

**Margin:** the chance is "just" reached or missed when it is less than 10 percentage points, or less than two standard errors if that is more, from the chance needed. The standard error is `sqrt(needed * (1 - needed) / n_samples)`. So with 100 samples and 50% needed the limit is 10 points, and with 10 samples 32 points. A distance of exactly the limit is "clearly" (allow for floating-point error: `0.6 - 0.5 < 0.1`). Near 0% or 100% the 10 points shrink to the room there is: with 95% needed, a chance of 100% is "clearly" reached (with enough samples). A chance equal to the chance needed is always "just". With few samples "just" does not mean that the two percentages are near each other (80% with 50% needed and 10 samples), so the caveats for the district health officer and the decision maker say that the result is uncertain, not close. Both numbers are provisional (`TODO(expert group)`).

**The threshold rule for the decision maker:** the reply is a two-sentence summary, so code writes how an outbreak was defined as the first caveat (code `threshold_rule`, from the facts key), as evaluation does with `alert_policy`. It replaces `short_baseline` for that audience, so it must carry that warning whenever `short_baseline` applies.

**Not judged:** when no complete past year is known yet, or the place has too few past values for that time of year (seasonal needs two years). `near_limit`, `short_baseline`, `zero_threshold` and `thresholds_unvalidated` are then left out, since there is no threshold to describe.

**Prompt:** the system prompt is put together per forecast, from the parts that apply to its case (`prompt/signal/shared.py`, `case_of`): in the XAI eval runs the models copied prompt text for other cases. `SYSTEM_PROMPTS` holds the version with every part, for the prompt hash. The prompt holds no fact from the forecast. For "just" the reply is asked to say that the result is uncertain, not that the two chances are close, since that is wrong with few samples (see "Margin"). Without a threshold rule in the facts, the reply names no method and no number of years, and the check rejects both.

**Check steps** (`check/signal/steps.py`): numbers in their right role, status words, place names, place and period, signal or not and at which level, closeness, certainty, threshold rule, caveats (a reply must not contradict one), and additions (causes, advice, text copied from the prompt). A pattern check cannot catch every misleading sentence: of 60 varied wrong sentences written after it was built, 19 passed (2026-12-28). The core facts (outcome, place, period, both chances) are the strongest part. `KNOWN_GAPS` and `KNOWN_FALSE_FAILURES` are in `tests/check/signal/test_steps.py`. Real replies from qwen2.5 14B and 32B were first checked on 2026-12-29 (CLIM-2382).

Caveat codes: `signal_not_outbreak` (with a signal: a warning, not a confirmed outbreak), `no_signal_not_safe` (without one: an outbreak can still happen), `not_judged` (no threshold could be computed), `near_limit` (margin "just"), `short_baseline` (fewer past years than requested, or fewer than 5 when the rule requests no number: seasonal always, percentile and C-SUM when set to all years; not when C-SUM used every year it could, `baseline_years_possible` in the contract: it also needs the period before and after, so when a number of years is requested it can use one less for the first and the last month or week of the year), `zero_threshold` (in `caveats_code_only`: the threshold is below 1, so a single case counts as an outbreak), `level_not_judged` (another level has no threshold), `backtest_signal` (from a test on past data, not a live signal), `default_policy` (chap-llm's default policy, not one the country set), `thresholds_unvalidated` (the limits for "just"). `near_limit`, `short_baseline` and `zero_threshold` are about the level in `chance` only, the same level as `threshold_rule`.

## Decisions

| Decision                                                                              | Reason                                                                                                                              |
| ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Build against chap-core v2.7.0.dev0 (editable install)                                | Code read = code run                                                                                                                |
| Do not use `outbreak_detection.py` (mean + 2×std)                                  | Removed from dev; current Chap uses `AlertPolicy`                                                                                 |
| Signals use the `local_default` policy (percentile 75, baseline 5 years, exceedance 0.5) unless the caller passes the chosen `signal_level` (percentile only) | Recorded in the contract via `AlertPolicyInfo.source` (`local_default` or `chosen`) |
| Adapter reads `.nc`, not `metrics.csv`                                            | The CSV loses per-location and per-horizon detail                                                                                   |
| Contract includes `n_outbreaks`, `n_alerts`, `n_evaluated`                      | Rates on few events are misleading without counts                                                                                   |
| `baseline_years_used` computed from actual data, not header                         | Header `historical_context_periods` overstates the data available                                                                 |
| XAI contract designed only after inspecting LIME output                               | Avoid designing for an unseen format                                                                                                |
| Provider-agnostic LLM client (any local backend)                                      | Chap runs locally in countries; data sovereignty and cost                                                                           |
| `source_facts` returned in every response                                           | Enables output check and prompt debugging without re-running                                                                        |
| chap_llm returns JSON, frontend renders                                               | Separation of concerns; Modeling App uses Highcharts                                                                                |
| Local LLM only in production; in development local Ollama or Claude (example or synthetic data only), no anonymization | Team decision 2026-11-25: data stays on the deployer's infrastructure, so location names are kept. Client warns on a non-local host |

## Privacy — where the LLM runs

**Rule: chap_llm sends facts only to an LLM the deployer controls (local / on-premise). External LLM APIs are not a supported deployment mode for now**

The countries that run Chap choose and operate their own local LLM; chap_llm does not call external APIs on their behalf. Because the data stays on the deployer's infrastructure, chap_llm does **no anonymization**: location names are kept, and the prompts may use them.

The facts layer is still the data-minimization boundary. It gives the LLM client derived, aggregated facts only.

### What the facts layer sends

| Data type                                             | Example             | Sent?                                                 |
| ----------------------------------------------------- | ------------------- | ----------------------------------------------------- |
| Location names                                        | "Vientiane"         | yes, in per-location detail (epidemiologist audience) |
| Model name / version                                  | "chap_ewars_v2"     | yes — not health data                                |
| Case counts                                           | 142 cases           | never — only derived metrics                         |
| Metric values                                         | CRPS=0.45, MAE=12.3 | yes — aggregated                                     |
| Sensitivity / specificity                             | 0.80 / None         | yes — no individual records                          |
| Years of past data, split dates                       | 2010–2011          | yes — calendar metadata                              |
| Signal counts                                         | tp=4, fp=1          | yes — aggregated counts                              |
| Patient-level or individual data, model training data | —                  | never                                                 |

### LLM client requirements

The client is provider-agnostic: any local server (Ollama, vLLM, llama.cpp, or any OpenAI-compatible endpoint) behind one interface. Two requirements follow from the rule above:

1. **Document the rule in the client config.** The config (and its docstring/README section) states that `base_url` must point to an LLM under the deployer's control, and that the deployer is responsible for where it runs.
2. **Warn on a non-local host.** At client start-up, if the `base_url` host is not loopback (`localhost`, `127.0.0.1`, `::1`) and not in an explicit `trusted_hosts` list in the config, log a warning that facts will be sent off this machine. It is a warning, not a block: on-premise servers on the local network are legitimate.

### Development and prototyping

Developers may use either a local Ollama server or Claude (through Anthropic's OpenAI-compatible endpoint) while prototyping. Claude is allowed **only with example or synthetic data** (the Laos `eval.nc`, or larger data we generate ourselves), never with real country data. The code is the same for both backends: switching is a config change. This is a development convenience, not a deployment mode; production use goes through a local LLM on a host the deployer controls.

What counts as example data: public, published datasets (climate-health-data, OpenDengue) count as example data, even though they hold real reported case counts. Data from a country deployment never does. Both Laos files in `tests/data/` come from such public datasets. Each file Claude may use is listed by hash in `tests/data/example_hashes.txt`. This reading was decided on 2026-12-10 and should be confirmed by the team.

## Keeping up with chap-core changes

Three kinds of change can happen in chap-core, and each requires a different response.

### Type 1 — Format change (file structure, variable names, API)

Only the adapter is affected. The contract, facts layer, prompts and eval harness notice nothing.

**How we handle it:** the adapter is the only place that imports from chap-core. Update the adapter, re-run tests. Everything else stays the same.

**Example already seen:** between v2.5.1 and v2.7.0, outbreak metrics were removed from the CLI. Only the adapter needed updating.

### Type 2 — Meaning change (how metrics or "outbreak" is defined)

This is dangerous because it can pass silently. The adapter still fills the contract, but the numbers mean something different and explanations become wrong without anything crashing.

**How we protect against it:**

1. **Use chap-core's own functions** (`calculate_metrics()`, `score()`, `label_cells()`) instead of reimplementing. When Chap changes its definition, we follow automatically.
2. **Include metadata in the contract.** `EvaluationResult` carries `schema_version`, `model_version`, and `AlertPolicyInfo` (strategy, quantile, baseline years, exceedance threshold). Every explanation states what it is built on.
3. **Contract tests against real output (golden files).** If numbers change after a chap-core update, the test fails immediately. See `tests/test_evaluation_adapter.py` — it compares against `chap-core/metrics.csv`.
4. **Pin the chap-core version and upgrade deliberately.** `pyproject.toml` uses an editable install from the clone. Upgrading the clone is a conscious act, not an accident.

### Type 3 — New result types or new audience needs

A normal evolution, not a breaking change.

**How we handle it:** add new fields as `Optional` in the contract. Old code continues to work. New code can use the new fields. Never remove or rename existing fields without a version bump in `schema_version`.

## Known limitations

- Laos example data has only ~3 years of history; thresholds are unstable.
- `specificity` can be `None` (no non-outbreak periods in test window). Never explain as "no false alarms".
- `crps_norm` is not comparable between locations in the same dataset.
- Backtests explain past performance; real signals come from `chap predict` or the API.
- Threshold strategy changes conclusions significantly — explanations must always state the strategy used.

## Open questions

See `QUESTIONS.md` (gitignored, local) for the full list. Key open items:

1. Exact Highcharts JSON schema the Modeling App frontend expects for `chart_data`.
2. REST API or CLI or both as the delivery mechanism for chap_llm.
3. Which local LLM backends and models do we recommend for production (Ollama/Mistral, vLLM, other)?
4. LIME: who computes the results (LIME takes minutes per forecast) and with which trained model? chap-llm reads chap-core's `explain()` output and does not train models; how Chap hands those results over is open.
5. **Context-dependent thresholds (CLIM-1881).** Classification bands in `facts/evaluation/_thresholds.py` are currently global constants. Whether one set of bands fits all diseases (malaria vs dengue), countries, and temporal resolutions (weekly vs monthly) is an open question for the reference group. If context-dependent thresholds are needed, the classifiers in `facts/evaluation/facts.py` will need to accept a context parameter. The current design supports this change without touching the contract or prompt layers.

## Status

- [X] chap-core v2.7.0.dev0 installed from clone; example evaluation run
- [X] `load_evaluation()` — global, per-location, per-horizon metrics, signal data, metadata
- [X] Tests: global metrics match `metrics.csv`; per-location averages match global; `specificity=None` case; short-baseline flag
- [X] Facts layer for evaluation (all three audiences) — `chap_llm/facts/`; bands in `facts/evaluation/_thresholds.py` are provisional
- [X] Prompt templates (all three audiences) — `chap_llm/prompt/`
- [X] Provider-agnostic LLM client
- [X] Output check (`check_reply`)
- [X] Result type as a parameter: registries per result type, so XAI and signals are added as new files
- [ ] `ExplanationResponse` built and returned (the model is in `contracts/response.py`)
- [ ] Eval harness (deterministic → LLM-as-judge → human calibration)
- [X] `load_signal()`, signal facts, prompts and check steps
- [x] Signals in the eval harness, and a first run on real replies (CLIM-2382)
- [X] LIME runs inspected (5 seeds) and XAI contract agreed — `contracts/xai.py`
- [X] `load_xai()`, XAI facts, prompts and check steps (adapter merged in #20; facts in #21; prompts and check in #22; integration in #23)
