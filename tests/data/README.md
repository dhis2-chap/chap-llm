# Test data

Example data only. Nothing here comes from a live deployment.

| File | What it is |
|---|---|
| `eval.nc` | A small chap-core model-evaluation (backtest) result, 20 KB. Input for the adapter tests. |
| `metrics.csv` | chap-core's own global metrics for the same backtest. The adapter tests check our numbers against it. |
| `lao_naive_eval.nc` | A larger chap-core backtest, 1 MB: 16 Lao provinces, 24 splits, 3 horizons. Has outbreaks and non-outbreaks, so specificity and the horizon trend can be judged. For the facts tests and the eval harness (CLIM-2178). |
| `example_hashes.txt` | The files that may be sent to Claude in development (see `chap_llm/llm/example_data.py`). |

Both `.nc` files contain observed case counts (`observed`, `historical_observed`). That is
fine for this public example data. Never add data from a real deployment here.

## `eval.nc` and `metrics.csv`

- Copied from `../chap-core/` on 2026-11-30. In chap-core both files are untracked,
  so they would not exist for CI or for other contributors.
- Dataset: chap-core's tracked example data `example_data/laos_subset.csv` (Laos
  dengue, 3 locations: Bokeo, Savannakhet, Vientiane[prefecture], 2010 to 2012).
  The `observed` values in `eval.nc` match that file.
- Model: chap-core's test fixture `tests/fixture_models/naive_python_model_uv`
  (a naive model, not a real forecast). Future weather: climatology.
- Created 2026-11-06 with chap-core `2.7.0.dev0` (stored in the file's attributes).
- The exact command was not recorded. It matches the "Complete Example" in chap-core's
  `docs/chap-cli/evaluation-workflow.md` (run from chap-core):
  `chap eval --model-name tests/fixture_models/naive_python_model_uv --dataset-csv example_data/laos_subset.csv --output-file eval.nc --backtest-params.n-splits 2 --backtest-params.n-periods 1`

It checks that real chap-core output loads and that the numbers match chap-core.
It is too small to exercise the facts layer: 2 splits, 1 horizon, 6 evaluated points,
6 outbreaks and 0 non-outbreaks (so specificity is `None` and the horizon trend is
`unknown`). Use `lao_naive_eval.nc` for that, or the synthetic data in `tests/factories.py`.

If chap-core changes its output format, regenerate `eval.nc` and `metrics.csv`
together.

## `lao_naive_eval.nc`

Created 2026-12-10 with chap-core `2.7.0.dev0`.

**Dataset:** `lao/chap_LAO_admin1_monthly.csv` from https://github.com/dhis2/climate-health-data,
at commit `dbae79cfe38ae2214479863fa0ae7e2a0783f433` (SHA-256 of the CSV:
`19488aa1fc4d961ae1a6aeb75b874789576877664fce47713628f497a06fff56`). Dengue cases from
OpenDengue, 18 provinces, monthly 1998-01 to 2010-12. The repo has no licence file; the
team confirmed it may be used, as the team already does, and it is not live data.

The case counts come from OpenDengue. Its website is under CC BY 4.0 (the dataset's own
licence was not checked), and it asks users to cite:
- Clarke J et al. (2024). A global dataset of publicly available dengue case count data.
  *Scientific Data*.
- The OpenDengue database, https://doi.org/10.6084/m9.figshare.24259573 (the version
  used by climate-health-data is not stated).

**Steps to regenerate:**

1. Download the CSV at the commit above:
   `curl -sfL https://raw.githubusercontent.com/dhis2/climate-health-data/dbae79cfe38ae2214479863fa0ae7e2a0783f433/lao/chap_LAO_admin1_monthly.csv -o chap_LAO_admin1_monthly.csv`
2. Prepare it: names instead of ISO codes in `location` (so the facts, the replies and
   the name check see "Attapeu", not "LA-AT"), and drop the two provinces with no case
   data in the test window (Vientiane has none at all, Xaisomboun none from 2006):
   ```python
   import pandas as pd
   d = pd.read_csv("chap_LAO_admin1_monthly.csv")
   d["location"] = d["location_name"]
   d = d.drop(columns=["location_name"])
   d = d[~d["location"].isin(["Vientiane", "Xaisomboun"])]  # "Vientiane Capital" stays
   d.to_csv("lao_admin1_monthly_names.csv", index=False)
   ```
   Result: 16 provinces, 2496 rows, 17 missing case values (Phongsaly, Xekong).
   SHA-256: `5b2558f338feb7f1cbab8acefb267789d8e7c62cf5b19ab58596c022a386c889`.
3. Run the evaluation in an empty folder. Copy the model in and pass a **relative**
   `--model-name`: chap stores it as given in the file, and our facts send it to the LLM,
   so an absolute path would leak a local user name.
   ```
   mkdir -p fixture_models
   cp -R <chap-core>/tests/fixture_models/naive_python_model_uv fixture_models/
   <chap-llm>/.venv/bin/chap eval \
     --model-name fixture_models/naive_python_model_uv \
     --dataset-csv lao_admin1_monthly_names.csv --output-file lao_naive_eval.nc \
     --backtest-params.n-splits 24 --backtest-params.n-periods 3
   ```
   About 25 s. The warnings about unused columns are expected: the naive model ignores
   the climate columns and population.
4. Run `uv run pytest tests/facts/test_lao_large_evaluation.py`, then replace the hash in
   `example_hashes.txt` (a regenerated file has a new hash and must be approved again).

**Why 24 splits:** the forecasts then cover 2008-11 to 2010-12, a low year, a normal
year and the 2010 epidemic. With fewer splits the test window falls inside the epidemic
and almost every point is an outbreak.

**Not reproducible byte for byte:** the naive model draws random samples, so each run
gives slightly different numbers and a new hash. The tests check the shape and that the
statuses can be judged, not exact values.

**What it gives** (epidemiologist facts): 1146 evaluated points, 595 outbreaks and 551
non-outbreaks, sensitivity 0.6 (moderate), specificity 0.332 (low), trend stable,
coverage 10-90 too narrow and 25-75 well calibrated, bias underestimates, 5 of 5
baseline years, caveats: backtest_only, thresholds_unvalidated, model_version_unknown.
