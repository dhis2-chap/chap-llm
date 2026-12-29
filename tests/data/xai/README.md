# XAI (LIME) test data

Public example data only. Input for `tests/adapter/test_xai.py`. The rounded numbers in
`tests/factories_xai.py` come from these files.

| File | What it is |
|---|---|
| `minimalist/seed_0..4.json` | LIME for `minimalist_example_uv`, Bokeo, horizon 1, seeds 0-4 |
| `multistep/seed_0..4.json` | LIME for `chapkit_simple_multistep_model`, Bokeo, horizon 1, seeds 0-4 |
| `laos_subset.csv` | The data of the minimalist run, to compute its segment periods |
| `lao_admin1_monthly_names_bokeo.csv` | The Bokeo rows of the multistep run's data, to compute its segment periods |
| `synthetic_no_main_driver/seed_0..4.json` | **Synthetic**, from `minimalist/`: drivers judged, none qualifies |
| `synthetic_too_few_features/seed_0..4.json` | **Synthetic**, from `minimalist/`: too few features with weight to judge |
| `minimalist_<place>/seed_0..4.json` | LIME for `minimalist_example_uv`: Savannakhet and Vientiane at horizon 1, Bokeo at horizon 2 (`_bokeo_h2`) |
| `multistep_<place>/seed_0..4.json` | LIME for `chapkit_simple_multistep_model`: Savannakhet and Vientiane Capital at horizon 1, Bokeo at horizon 2 (`_bokeo_h2`) |

## The seed files

Made on 2026-12-21 (CLIM-2297, FINDINGS §22) with chap-core `2.7.0.dev0`, at about commit
`ea50a425` (chap-core's HEAD that day; the run did not record it). Each holds what
`explain()` returned for one seed, as written by the spike script that became
`scripts/run_lime.py`: `model`, `location`, `horizon`, `seed`, `params`, `seconds`,
`metrics`, `coefficients` (and `csv` in the multistep files). Copied from the spike's
results folder; the only change is the multistep `model` value (below).

Both runs: trained first on the whole CSV, then `explain(model, dataset, "Bokeo", horizon=1,
seed=s, return_metrics=True, save=False, plot=False)` with granularity 10, 300
perturbations, ridge surrogate, uniform segmenter, background sampler, pairwise weighter.

- **minimalist:** `minimalist_example_uv` from github.com/dhis2-chap/minimalist_example_uv at
  commit `5cd8a12` (a linear regression on rainfall and mean_temperature only). Data: chap-core's
  `example_data/laos_subset.csv` (3 locations, 2010-01 to 2012-12). About 5 minutes per seed.
  The files have no `csv` key.
- **multistep:** `chapkit_simple_multistep_model` at commit `409ec80d`, served locally as a
  chapkit service (see "Simple Multistep" in `../README.md`), config
  `additional_continuous_covariates: [rainfall, mean_temperature]`. Data: the prepared large
  Laos CSV `lao_admin1_monthly_names.csv` (16 provinces, 1998-01 to 2010-12, SHA-256
  `5b2558f3...c889`; how to make it: `../README.md`, `lao_naive_eval.nc`, steps 1 and 2).
  About 11 minutes per seed. The spike script stored the local service address as `model`;
  it was replaced with `chapkit_simple_multistep_model` in these copies (the only change).
  `load_xai` refuses an address as the model name, and `scripts/run_lime.py` no longer
  stores one.

## The runs with more places and horizon 2

Made on 2026-12-28 (FINDINGS §26, bigger eval step 2) with `scripts/run_lime.py` and chap-core
`2.11.0.dev0`, copied unchanged from its output folders. The same models, commits, config,
data and `explain()` settings as above, with `--horizon 2` for the `_bokeo_h2` folders. The
minimalist runs read `laos_subset.csv` and the multistep runs the full
`lao_admin1_monthly_names.csv` (SHA-256 `5b2558f3...c889`). The script writes everything the
adapter needs, `segment_periods` included, so these folders need no CSV here. They also
record `model_declares`, `model_config`, `training_id` and `chap_core_version`; `csv` holds
the file name only.

| Folder | Location | Horizon | Main drivers | Fit (R²) |
|---|---|---|---|---|
| `minimalist_savannakhet` | Savannakhet | 1 | temperature down, rainfall down | good (0.94) |
| `minimalist_vientiane` | Vientiane[prefecture] | 1 | temperature down, rainfall down | good (0.96) |
| `minimalist_bokeo_h2` | Bokeo | 2 | temperature in forecast period 2 up | good (0.88) |
| `multistep_savannakhet` | Savannakhet | 1 | cases in 2009-04 to 2010-12 up, temperature down | weak (0.44) |
| `multistep_vientiane_capital` | Vientiane Capital | 1 | cases in 2009-04 to 2010-12 up, rainfall down | good (0.69) |
| `multistep_bokeo_h2` | Bokeo | 2 | temperature in 2009-04 to 2010-12 down | weak (0.21) |

## The CSVs

The spike files store no segment periods, so the adapter computes them from the data the
run used (only the location's time periods matter).

- `laos_subset.csv`: chap-core's tracked `example_data/laos_subset.csv`, copied unchanged
  (SHA-256 `9f9db6714170f338cc1481dde66c606046034f0d81c51e3b3f65d17e5d6f012a`).
- `lao_admin1_monthly_names_bokeo.csv`: the 156 Bokeo rows of `lao_admin1_monthly_names.csv`
  (the full file is 211 KB and not needed: chap-core segments the explained location's
  history only). Made with:
  ```python
  d = pd.read_csv("lao_admin1_monthly_names.csv")
  d[d["location"] == "Bokeo"].to_csv("lao_admin1_monthly_names_bokeo.csv", index=False)
  ```
  SHA-256 `04505b555b8d0d09bde22dbf185d981a214813b604d273969b2b6dbbafc55269`.

## The synthetic folders

Made by `scripts/make_synthetic_xai.py` from the `minimalist/` seed files, for eval cases no
real run here gives (FINDINGS §26, bigger eval step 2). Only the coefficients change; each
file has a `synthetic` key that says how. The output is the same on every run.

- `synthetic_no_main_driver`: the sign of every coefficient in seeds 1 and 3 is flipped, so
  no feature keeps one direction: an empty `main_drivers` and the `no_main_driver` caveat.
- `synthetic_too_few_features`: every feature but the four largest in seed 0 is 0 in every
  seed, so fewer than `MIN_FEATURES` have weight: `main_drivers` null and `too_few_features`.

The R² and the other metrics are the real run's: they no longer describe these
coefficients, and nothing tests them.

Both CSVs hold observed case counts. That is fine for this public example data. Never add data
from a real deployment here.
