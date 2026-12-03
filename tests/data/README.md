# Test data

Example data only. Nothing here comes from a live deployment.

| File | What it is |
|---|---|
| `eval.nc` | A chap-core model-evaluation (backtest) result, 20 KB. Input for the adapter tests. |
| `metrics.csv` | chap-core's own global metrics for the same backtest. The adapter tests check our numbers against it. |

## Provenance

- Copied from `../chap-core/` on 2026-11-30. In chap-core both files are untracked,
  so they would not exist for CI or for other contributors.
- Dataset: chap-core's tracked example data `example_data/laos_subset.csv` (Laos
  malaria, 3 locations: Bokeo, Savannakhet, Vientiane[prefecture]). The `observed`
  values in `eval.nc` match that file.
- Model: chap-core's test fixture `tests/fixture_models/naive_python_model_uv`
  (a naive model, not a real forecast). Future weather: climatology.
- Created 2026-11-06 with chap-core `2.7.0.dev0` (stored in the file's attributes).
- The exact command that produced the files was not recorded. If you regenerate
  them, write it here.

`eval.nc` contains observed case counts (`observed`, `historical_observed`). That is
fine for this public example data. Never add data from a real deployment here.

## What this data does and does not cover

It checks that real chap-core output loads and that the numbers match chap-core.
It is too small to exercise the facts layer: 2 splits, 1 horizon, 6 evaluated points,
6 outbreaks and 0 non-outbreaks (so specificity is `None` and the horizon trend is
`unknown`). The classifier and caveat logic is tested on synthetic data
(`tests/factories.py`), not on this file.

If chap-core changes its output format, regenerate `eval.nc` and `metrics.csv`
together.
