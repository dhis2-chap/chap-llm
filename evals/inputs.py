"""The evaluation files the harness runs on, and where results go.

All are chap-core results from public example data (tests/data/README.md), and all are
on the approved list, so Claude may be a writer. Real country data never goes here.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data"
APPROVED_LIST = DATA / "example_hashes.txt"
RUNS = Path(__file__).resolve().parent / "runs"  # gitignored: replies hold location names

INPUTS = {
    "laos_small": DATA / "eval.nc",  # 3 provinces, 2 splits, 1 horizon, no non-outbreaks
    # lao_large is the naive model; the name stays, because earlier runs are recorded under it.
    "lao_large": DATA / "lao_naive_eval.nc",  # 16 provinces, 24 splits, 3 horizons
    # The same data and backtest as lao_large, other Chap forecast models:
    "lao_seasonal_median": DATA / "lao_seasonal_median_eval.nc",  # built-in baseline
    "lao_simple_multistep": DATA / "lao_simple_multistep_eval.nc",  # rainfall, mean temperature
}
