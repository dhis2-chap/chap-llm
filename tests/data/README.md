# Test data

Example data only. Nothing here comes from a live deployment.

| File | What it is |
|---|---|
| `eval.nc` | A small chap-core model-evaluation (backtest) result, 20 KB. Input for the adapter tests. |
| `metrics.csv` | chap-core's own global metrics for the same backtest. The adapter tests check our numbers against it. |
| `lao_naive_eval.nc` | A larger chap-core backtest, 1 MB: 16 Lao provinces, 24 splits, 3 horizons. Has outbreaks and non-outbreaks, so specificity and the horizon trend can be judged. For the facts tests and the eval harness (CLIM-2178). |
| `lao_seasonal_median_eval.nc` | The same Lao data and backtest as `lao_naive_eval.nc`, with Chap's built-in seasonal median baseline. For the eval harness. |
| `lao_simple_multistep_eval.nc` | The same Lao data and backtest, with the Model Marketplace's Simple Multistep model using rainfall and mean temperature. For the eval harness. |
| `xai/` | Real LIME results (5 seeds, two models, Bokeo) and the data they need, for the XAI adapter tests. Provenance in `xai/README.md`. |
| `example_hashes.txt` | The files that may be sent to Claude in development (see `chap_llm/llm/example_data.py`). |

The `.nc` files contain observed case counts (`observed`, `historical_observed`). That is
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
4. Run `uv run pytest tests/facts/evaluation/test_lao_large_evaluation.py`, then replace the hash in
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

## `lao_seasonal_median_eval.nc` and `lao_simple_multistep_eval.nc`

Made on 2026-12-17 (CLIM-2178) on a CPU, from the same prepared CSV and with the same
backtest settings as `lao_naive_eval.nc` (steps 1 and 2 above, 24 splits, 3 periods).
The naive model always gives a stable trend and underestimates; these give the eval
harness other fact patterns.

**Not only the model differs:** these files were made with chap 2.10.0.dev0
(`evaluation_format_version` 2, with a `population` variable), `lao_naive_eval.nc` with
chap 2.7.0.dev0 (neither). The outbreaks are the same in all three files (a test checks
this), so the scoring of signals did not change; differences in the other metrics could
still partly come from the chap version.

**Seasonal median**, a Chap built-in baseline (no covariates, spec version 3). About 7 s:
```
<chap-llm>/.venv/bin/chap eval --model-name builtin:seasonal_median \
  --dataset-csv lao_admin1_monthly_names.csv --output-file lao_seasonal_median_eval.nc \
  --backtest-params.n-splits 24 --backtest-params.n-periods 3
```
Built-in models use a fixed seed, so a rerun gives the same numbers (not the same hash: the file stores `created_date`).

**Simple Multistep** 0.1.5 from the Model Marketplace: a random forest in skpro's
`ResidualDouble` (probabilistic), with 6 lagged case values per place, rolled forward one
period at a time. Covariates: rainfall and mean_temperature. Run without Docker, as a
local chapkit service from the pinned commit:
```
git clone https://github.com/chap-models/chapkit_simple_multistep_model
cd chapkit_simple_multistep_model && git checkout 409ec80dcbd23b1294c6e4f2150e0b550c1c1444
uv sync --frozen --python 3.13
uv run --frozen uvicorn chapkit_simple_multistep_model.main:app --host 127.0.0.1 --port 8765
```
Then, in the folder with the CSV and a `model_config.yaml` holding
`additional_continuous_covariates: [rainfall, mean_temperature]`:
```
<chap-llm>/.venv/bin/chap eval --model-name http://127.0.0.1:8765 --run-config.is-chapkit-model \
  --model-configuration-yaml model_config.yaml \
  --dataset-csv lao_admin1_monthly_names.csv --output-file lao_simple_multistep_eval.nc \
  --backtest-params.n-splits 24 --backtest-params.n-periods 3 --strict
```
About 1 minute. **The service address was replaced afterwards.** For a chapkit service
chap stores the address (`http://127.0.0.1:8765`) as `model_name`, and our facts send
`model_name` to the LLM. It also stores it as `source_url` and `rest_api_url` inside the
`model_info` attribute. The new `model_name` is the model's Model Marketplace id
(`chapkit_simple_multistep_model`, with underscores). The hyphenated name in
`model_info` (`chapkit-simple-multistep-model`) is the service id and is left as it is.
Changed, and nothing else:
```python
import json, netCDF4
with netCDF4.Dataset("lao_simple_multistep_eval.nc", "r+") as ds:
    ds.setncattr("model_name", "chapkit_simple_multistep_model")
    info = json.loads(ds.getncattr("model_info"))
    info["source_url"] = ("https://github.com/chap-models/chapkit_simple_multistep_model/"
                          "tree/409ec80dcbd23b1294c6e4f2150e0b550c1c1444")
    info["rest_api_url"] = None
    ds.setncattr("model_info", json.dumps(info))
```
netCDF keeps the bytes of a replaced attribute in the file, so the file was then copied
into a new one with the same groups, dimensions, variables and attributes (netCDF4 in
Python; `xarray.testing.assert_identical` confirms the copy is identical). A test checks
that neither file holds a local address.
SHA-256 as chap wrote it: `aaffa3956f8b71f6de0268c2c7a74580c667426587cd1c80cd7cd3de483d71a0`;
committed: `d3c930c5722eea5ff5ed4d088b96474067c96a9beb6f53414b54062f30936273`.
The random forest is not seeded, so a new run gives slightly different numbers.

**What they give** (epidemiologist facts; outbreaks are the same as for the naive model,
because they come from the reported cases alone):

| | Seasonal median | Simple Multistep |
|---|---|---|
| Bias | underestimates (0.162) | overestimates (0.606) |
| Horizon trend | stable | degrades with horizon |
| 80% / 50% band | too narrow / well calibrated | too narrow / well calibrated |
| Signals raised | 42 | 961 |
| Sensitivity | 0.066, low | 0.968, high |
| Specificity | 0.995, high | 0.301, low |
| Caveats | backtest_only, thresholds_unvalidated | backtest_only, thresholds_unvalidated |

Tests: `tests/facts/evaluation/test_more_forecast_models.py`.
