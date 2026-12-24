---
name: run-chap-llm
description: Run, drive, and test chap-llm. Use when asked to run chap-llm, try the pipeline (adapter, facts, prompt) on an eval.nc file or the XAI (LIME) examples, see the facts or prompts for an audience, call the LLM and check its reply, or run its pytest suite.
---

`chap_llm` is a library with no server or UI. It returns JSON and prompt strings. "Running" it means calling the pipeline. Paths are relative to the repo root. Verified on macOS (Darwin), not a Linux container.

The pipeline is `adapter -> contract -> facts -> prompt -> LLM -> check -> eval`, for two result types: `evaluation` (model evaluation results) and `xai` (LIME explanations of one forecast). The driver below stops at the prompt and calls no LLM.

## Prerequisites

- `uv` and Python >= 3.13 (`.python-version` says 3.13).
- A clone of chap-core at `../chap-core`, v2.10.0 or newer. It is an editable path dependency in `pyproject.toml`.

## Setup

```bash
uv sync --extra dev
```

## Run up to the prompt (no LLM)

```bash
uv run python .claude/skills/run-chap-llm/driver.py                        # evaluation facts, epidemiologist
uv run python .claude/skills/run-chap-llm/driver.py --audience decision_maker --show all
uv run python .claude/skills/run-chap-llm/driver.py --type xai             # XAI facts, minimalist example
uv run python .claude/skills/run-chap-llm/driver.py --type xai tests/data/xai/multistep --audience district_health_officer --show user
```

- `--type` takes `evaluation` (default) or `xai`. `--show` takes `facts` (default), `system`, `user` or `all`.
- The last line is `OK system=<n> chars user=<n> chars` on success.
- Evaluation input is an `eval.nc` file; the default is the committed Laos example `tests/data/eval.nc` (3 locations, 2 splits, max horizon 1).
- XAI input is a folder of `seed_<n>.json` files; the default is `tests/data/xai/minimalist`. The committed examples are `minimalist` and `multistep` (Bokeo, horizon 1, 5 seeds each, see `tests/data/xai/README.md`).
- A bad audience raises `ValueError: Unknown audience ...`. A missing file raises `FileNotFoundError`.

To call internals directly, use `uv run python -c '...'` with `load_evaluation` / `load_xai` (`chap_llm.adapter.evaluation`, `chap_llm.adapter.xai`), `build_evaluation_facts` (`chap_llm.facts`) / `build_xai_facts` (`chap_llm.facts.xai`), `build_prompt(facts, audience, result_type=...)` (`chap_llm.prompt`) and `check_reply(reply, audience, facts, result_type=...)` (`chap_llm.check.checker`). Or use the hand-made contracts in `tests/factories.py` (`make_result`) and `tests/factories_xai.py` (`make_lime_result`), which need no chap-core data.

## Run with an LLM (development only)

```bash
uv run python scripts/smoke_llm.py --backend ollama --model qwen2.5:3b          # connection test, no data
uv run python scripts/explain_evaluation.py --model qwen2.5:3b --audience epidemiologist
```

`explain_evaluation.py` runs the whole evaluation pipeline once, including the LLM call and the check. It defaults to a local Ollama server. `--backend claude` only runs on example files listed in `tests/data/example_hashes.txt`. There is no such script for XAI yet. `scripts/run_lime.py` makes new XAI seed files offline (about 5-11 minutes per seed).

## Test

```bash
uv run pytest tests/ -q     # about 1400 passed, 1 skipped, 5 xfailed in about a minute
```

The 5 xfailed are known false failures of the XAI reply check (correct wordings it still rejects), pinned in `tests/check/xai/test_steps.py`.

## Gotchas

- Every `uv` call prints `warning: VIRTUAL_ENV=... does not match the project environment path .venv` when a parent venv is active. It is harmless and `.venv` is still used. Filter it with `2>&1 | grep -v VIRTUAL_ENV`, or `unset VIRTUAL_ENV`.
- The Laos example has only 2 test periods and every cell is an outbreak. So `specificity` is `None`, `horizons.trend` is `"unknown"`, and `model_version` is `null`. These are expected, because absence is `None` and never 0.
- Every XAI facts dict carries the `thresholds_unvalidated` caveat until the expert group has decided the cut-offs in `chap_llm/facts/xai/_thresholds.py`.
- `build_prompt` raises `ValueError` if the facts were built for a different audience than the one you pass. Build facts and prompt with the same audience and result type.
- Do not edit `../chap-core`. The adapters only import from it.
- Never send real case data to an external LLM. The privacy rules are in `CLAUDE.md`.
