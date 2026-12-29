# Eval harness (CLIM-2178, CLIM-2376)

Measures how often LLM explanations are wrong, per writer model and audience. It runs
the real pipeline (adapter, facts, prompt, LLM, output check) on fixed inputs, saves every
reply, and counts the results. It is a development tool: it is not part of the installed
`chap_llm` package.

It works for every result type (evaluation, xai, signal). The run, check, judge,
report and resume code is the same for all. What differs per result type is in
`result_types.py` (how an input becomes facts, which files it reads, and what the judge
looks for) and in `inputs.py` (its inputs). A new result type adds an entry to each.

## Run it

From the repo root, with Ollama running for local writers:

```
uv run python -m evals.run --writers qwen2.5:3b,phi4-mini --inputs laos_small,lao_large --repeats 5 --name 2026-12-12_naive_model
uv run python -m evals.report evals/runs/2026-12-12_naive_model
uv run python -m evals.run --result-type xai --writers qwen2.5:7b --repeats 3 --name 2026-12-27_xai_first
```

- `--writers`: comma-separated model names. Only `anthropic:<model>` (for example
  `anthropic:claude-sonnet-5-5`) goes to Claude and needs `ANTHROPIC_API_KEY`; every
  other name goes to the local Ollama server. The prefix is explicit so that a local
  model's name can never send data off the machine.
- `--result-type`: `evaluation` (default), `xai` or `signal`. One run folder holds one result type,
  so its reports never mix their numbers.
- `--inputs`: comma-separated; the default is every input of the result type (`inputs.py`).
  The evaluation inputs are chap-core evaluations; the name does not always say which
  forecast model made it:

  | Input | Forecast model (Chap) | Data |
  |---|---|---|
  | `laos_small` | naive (`naive_python_model_uv`) | 3 Lao provinces, 2 splits, 1 horizon |
  | `lao_large` | naive (`naive_python_model_uv`) | 16 Lao provinces, 24 splits, 3 horizons |
  | `lao_seasonal_median` | seasonal median (built-in baseline) | same as `lao_large` |
  | `lao_simple_multistep` | Simple Multistep (rainfall, mean temperature) | same as `lao_large` |

  `lao_large` keeps its name, because earlier runs are recorded under it.

  The XAI inputs are LIME results for one forecast (one place, 1 or 2 months ahead): a folder of
  seed files, plus the CSV the run used for the two oldest runs (`tests/data/xai/README.md`). The edge cases read
  fewer seeds of the same real files, give them a declared input list, or are synthetic
  copies (`scripts/make_synthetic_xai.py`):

  | Input | Forecast model (Chap) | What it shows |
  |---|---|---|
  | `xai_minimalist` | `minimalist_example_uv` | 5 seeds, good fit, 2 main drivers |
  | `xai_multistep` | Simple Multistep | 5 seeds, weak fit, 3 main drivers |
  | `xai_multistep_1seed` | Simple Multistep | 1 seed: no main driver (`single_run`) |
  | `xai_multistep_2seeds` | Simple Multistep | 2 seeds: no main driver (`too_few_runs`) |
  | `xai_minimalist_undeclared_driver` | `minimalist_example_uv` | declared inputs: temperature only, so rainfall is a main driver the model does not declare (`unused_inputs_weighted`) |
  | `xai_minimalist_declared_not_covered` | `minimalist_example_uv` | declared inputs add humidity, which the explanation gives no weight (`declared_inputs_not_explained`) |
  | `xai_synthetic_no_main_driver` | `minimalist_example_uv` | synthetic: drivers judged, none qualifies (empty list, `no_main_driver`) |
  | `xai_synthetic_too_few_features` | `minimalist_example_uv` | synthetic: 4 features with weight, nothing judged (`too_few_features`) |
  | `xai_minimalist_savannakhet` | `minimalist_example_uv` | another place: good fit, 2 main drivers, both down |
  | `xai_minimalist_vientiane` | `minimalist_example_uv` | another place: good fit, 2 main drivers, both down |
  | `xai_minimalist_bokeo_h2` | `minimalist_example_uv` | 2 months ahead: 1 main driver, forecast-period temperature, up |
  | `xai_multistep_savannakhet` | Simple Multistep | another place: weak fit, past cases up, temperature down |
  | `xai_multistep_vientiane_capital` | Simple Multistep | another place: good fit, past cases up, rainfall down |
  | `xai_multistep_bokeo_h2` | Simple Multistep | 2 months ahead: weak fit, 1 main driver |

  The signal inputs are one forecast each (place, period, horizon) from the same Lao backtest
  files, judged against a signal policy from `signal_policies.py`. The forecast and the policy
  are part of the input's hash:

  | Input | Policy | What it shows |
  |---|---|---|
  | `signal_clear` | default | A clear signal, 78% against 50% needed |
  | `signal_just` | default | A signal, but the result is uncertain (56%) |
  | `signal_just_missed` | default | No signal, but the result is uncertain (42%), in May |
  | `signal_clearly_none` | default | Clearly no signal (7%) |
  | `signal_all_samples` | default | 100%: an outbreak is still not certain |
  | `signal_no_samples` | default | 0%: an outbreak is still possible |
  | `signal_short_history` | default | 4 of 5 years, and a threshold of 0 cases, which no LLM may see |
  | `signal_not_judged` | C-SUM, 1 year | No threshold for January, so no answer |
  | `signal_lower_level` | two levels | The lower level reached, the higher just missed |
  | `signal_two_levels_none` | two levels | Neither level reached |
  | `signal_seasonal` | seasonal | A clear signal with the seasonal method |
  | `signal_c_sum_january` | C-SUM | 4 of 5 years, which is all C-SUM can use in January |
- `--audiences`: default all three.
- `--repeats`: replies per case (default 5).
- `--temperature`: for local writers (default 0, the production setting). Claude rejects
  the parameter and runs at its own default.
- `--constrained-json`: send the reply JSON schema (PR #8).

A stopped run continues where it stopped: run the same command again. Calls that ended
in an `error` are tried again, and the report counts only their last result. A half-written last
line (the run was killed while writing) is dropped with a warning, and a last line without
its newline gets one before the next record. One run folder takes
one setting: resuming with another result type, `--temperature`, `--constrained-json` or a changed
writer prompt stops, so the report never mixes them (the settings, with the writer prompt version,
are in `runs/<name>/settings.json`). Runs before 2026-12-26 have no prompt version and do not
resume. Running on another
machine (for example a desktop for a medium model): run there, then copy the run folder
back and run the report anywhere.

## Files

| File | What it does |
|---|---|
| `inputs.py` | The inputs (chap-core results in `tests/data/`), each with its result type, and the results folder. |
| `result_types.py` | Per result type: how an input becomes facts, which files it reads, and the judge's glossary and error types. |
| `signal_policies.py` | The signal policies the signal inputs are judged against. |
| `writers.py` | Writer model name to `LLMConfig`, with the same settings as `scripts/explain_evaluation.py`. |
| `run.py` | Step 1: input × audience × writer × repeat → prompt → reply → output check → one JSON line. |
| `report.py` | Layer 1 report (output check): counts per writer and audience. |
| `judge.py` | Layer 2 (LLM judge): judges the replies and writes its reports. |
| `header.py` | The header every report starts with: date, code version, run, inputs. |
| `overview.py` | Every run so far, both layers, one column per run → `runs/OVERVIEW.md`. |
| `reference_packs.py` | Packs for the reference group (CLIM-1881), see below → `reference_group/packs/` (gitignored). |
| `edge_cases.py` | Made-up edge cases for the packs, made from the large Lao example. |
| `runs/<name>/` | Results (see below). **Gitignored.** |

Name a run folder by date and the Chap model or purpose, for example `2026-12-12_naive_model`
(the forecast model behind the inputs was `naive_python_model_uv`). The data is
the history: `replies.jsonl` and `judgements.jsonl` are only appended to. A report is a
view of the data, so `reports/` holds only the latest one per layer (and per judge), and
it can be rebuilt at any time; its header says when it was made. Numbers that back a
decision go into FINDINGS.md.

```
runs/2026-12-12_naive_model/
  replies.jsonl, settings.json     data, layer 1
  judgements.jsonl                 data, layer 2 (every judge and prompt version)
  reports/                         the latest reports
  archive/                         older material kept on purpose (optional)
```

| File | What | Share? |
|---|---|---|
| `replies.jsonl`, `settings.json` | The replies and the run's settings | No: reply text |
| `judgements.jsonl` | The judge's verdicts, per statement | No: reply text |
| `reports/layer1_check.md` / `.json` | Layer 1 report | Yes: counts only |
| `reports/layer1_failed_replies.md` | Every failed reply, to sort by hand | No: reply text |
| `reports/layer2_judge_<judge>.md` | Layer 2 report with examples to read by hand | No: reply text |
| `reports/layer2_judge_<judge>_counts.md` / `.json` | Layer 2 report, counts only | Yes |

Layer 1 is code (the output check): it gives the same answer every time but cannot see
meaning. Layer 2 is an LLM judge: it reads meaning, but it can be wrong and can vary.
Every report starts with a header (date, code branch and commit, run, writers, settings,
inputs with their hash) and ends with a "How to read this" section.

Each line of `replies.jsonl` has: the result type (lines from before XAI have none: they
are evaluation), the input and its SHA-256 (for an input of several files, the SHA-256 of
their names and hashes, and for a signal input also of the forecast and the policy), the audience, the writer and
backend, the repeat number, the temperature, whether the schema was sent, the status, the
raw reply, the check problems and the failed check steps, the error message, and the
time taken. The status is one of:
- `ok`: the output check passed,
- `failed`: the output check found problems (`failed_steps` says which steps),
- `cut_off`: the reply stopped at max_tokens; the partial text is saved,
- `empty`: the server answered but the reply had no text (the model's failure),
- `error`: the call failed (server down, timeout); the run goes on.

The time is the model call only, not the output check.

## The layer 1 report

Per writer and audience: calls, pass rate, counts per status, which check steps failed
and how often, distinct replies per case, and the median time.
- **Pass rate** is `ok` out of all calls except `error` (server down, timeout), which
  says nothing about the model. `cut_off` and `empty` count as not passed.
- **Distinct replies per case** is how many different texts the repeats of one case (one input for one audience) gave,
  counting only complete replies (`ok` or `failed`). 1.0 means the repeats were copies
  (usual at temperature 0), so more repeats add nothing.
- If an input file was regenerated (new hash) between runs, only the replies to its newest
  version are counted, per writer and audience, and the report says how many were left out.
- **Median time** is over the calls that did not end in an `error`.

The report has counts only, never reply text. Next to it, `reports/layer1_failed_replies.md`
lists every distinct failed reply with its failed steps, problems and text, and two boxes:
the check was right (the reply is wrong) or wrong (a correct reply rejected, a false
failure). Sorting it by hand gives the false-failure count per step. It holds reply text,
so it stays in `runs/`.

Layer 1 cannot see a wrong meaning in plain
words ("sensitivity is unknown" when the facts say high, see FINDINGS §15): that is
layer 2, the LLM judge, below.

## Layer 2, discovery: the LLM judge

```
uv run python -m evals.judge evals/runs/2026-12-12_naive_model --judge anthropic:claude-sonnet-5-5 --sample 30
```

The judge reads each reply against its facts. It splits the reply into statements, one
claim each, and gives every statement a verdict: `supported`, `contradicted` or
`not_in_facts`. A statement that is not supported gets a type from its result type's list,
or `other` with a description. Evaluation: `status`, `direction`, `reason`, `unsupported`,
`judged_unknown`, `overgeneralised` (true for a part, said of the whole; found in the first
discovery run). XAI: `causal`, `driver` (a non-driver called a driver), `direction`,
`size` (an effect size the facts do not give), `certainty` (more or less trust than the
facts give), `unsupported`. Signal: `outcome`, `level`, `chance`, `closeness`, `certainty`
(an outbreak called certain, or a place called safe), `threshold_rule`, `cause_or_advice`,
`unsupported`. The list stays open on purpose, to find kinds of error we have
not defined. Each result type has its own judge prompt (its fact glossary and types); for a
signal, the glossary has only the parts for that forecast, as in the writer's prompt. Numbers are left to layer 1, and the audience is not given to
the judge (layer 1 checks the audience rules).

- A model never judges its own replies.
- Claude judges only approved example inputs, like the writers.
- Only replies that parsed are judged (`ok`, or `failed` at a step other than `parse`).
- Each distinct reply text is judged once: at temperature 0 the repeats are often
  copies, and judging them again would count one error many times.
- `--sample N` takes one reply from each writer, audience and input in turn, so every
  group is covered. A stopped run continues where it stopped, and judge calls that
  failed are tried again; a report counts only the last judgement of each reply.
- An error is a `contradicted` or a `not_in_facts` statement. The first discovery run
  showed that `not_in_facts` holds wrong and made-up claims, not harmless extras.

Each judgement records its result type and the judge prompt version (a hash of the judge's system prompt,
the format of its user message, and its schema). A judgement made with another version is judged again and left out of the
report, so a report never mixes two prompts; the header names the version.

The reports: errors per reply per writer and audience, errors by type, and (full report
only) an example per type and every `other` and `not_in_facts` statement to read by
hand. `--report-only` rewrites the reports without calling the judge.

## Checking the judge without people (XAI)

```
uv run python -m evals.judge_check evals/runs/2026-12-29_xai_bigger --judge anthropic:claude-sonnet-5-5
```

Measures the judge on errors whose answer code knows, from a judged run folder: errors planted
by code into replies that passed both layers (in wordings the writers really used; numbers are
left out, since layer 1 owns them), the same replies unchanged (false alarms), and a sample
judged again (stability). A planted error counts as found only when the judge flags that
sentence. It also gives, with no judge call, how often the judge flagged a reply the output
check failed. Limits (bigger-eval plan, FINDINGS section 27): at least 90% of planted wrong
meanings found, at most 5% false alarms, at least 90% the same answer. It cannot measure what
code cannot plant ("overstates trust" in new words, "not in the facts"): that still needs
people's labels. Writes `<run>/judge_check/calls.jsonl` (resumable) and `report.md` (holds
reply text: keep it in runs/). About 190 judge calls with the defaults.

## The overview of all runs

```
uv run python -m evals.overview
```

Writes `runs/OVERVIEW.md`: one section per result type, and in it one column per run folder (sorted by name, so by date), with
the layer 1 pass rate and the layer 2 errors per reply for each writer and audience.
Layer 2 has one table per judge and judge prompt version, so different judges are never
mixed in one number. The numbers are rebuilt from each run's data, never read from old
report files. Counts only, but it stays local with the runs; numbers that back a
decision go into FINDINGS.md.

## Packs for the reference group

```
uv run python -m evals.reference_packs
```

Writes one pack per example and audience to `reference_group/packs/`: a reader card, the
facts the LLM gets with the rule behind each label, the sentences code adds, and a form
for the expert's reference (key points, must not say, model answer, feedback on the
labels). Everything is built from the pipeline's code, so regenerate the packs after the
facts, thresholds, caveats or prompts change. The wording follows the team's
`terminology.yaml` (dhis2-chap/user-stories). `reference_group/` also holds the
guidelines for the group, and stays local for now.

`edge_cases.py` adds made-up cases the real examples do not show: no outbreaks with
accuracy that could not be rated, too few places and periods without an outbreak with
forecasts that get worse further ahead, and a model that looks strong but has too few
outbreaks to judge. Each takes the large Lao example and changes only what the case
needs; its packs are named `pack_edge_<case>_<audience>.md` and say so in the header.

## Privacy

- `replies.jsonl` holds the replies, which hold location names. `runs/` is gitignored;
  never commit a run on real data.
- A Claude writer or judge only runs when every file every input reads (for XAI, each seed
  file and the CSV) is on `tests/data/example_hashes.txt`. The
  check runs before anything is called or written. Public, published datasets count as
  example data, deployment data never does (ARCHITECTURE.md, Privacy).
