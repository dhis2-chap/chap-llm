"""The inputs the harness runs on, and where results go.

All are chap-core results from public example data (tests/data/README.md and
tests/data/xai/README.md), and every file they read is on the approved list, so Claude
may be a writer or the judge. Real country data never goes here.
"""

from pathlib import Path

from evals.result_types import Input

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data"
XAI = DATA / "xai"
APPROVED_LIST = DATA / "example_hashes.txt"
RUNS = Path(__file__).resolve().parent / "runs"  # gitignored: replies hold location names

_BOKEO = XAI / "lao_admin1_monthly_names_bokeo.csv"
_SUBSET = XAI / "laos_subset.csv"

INPUTS: dict[str, Input] = {
    "laos_small": Input("evaluation", DATA / "eval.nc"),  # 3 provinces, 2 splits, 1 horizon, no non-outbreaks
    # lao_large is the naive model; the name stays, because earlier runs are recorded under it.
    "lao_large": Input("evaluation", DATA / "lao_naive_eval.nc"),  # 16 provinces, 24 splits, 3 horizons
    # The same data and backtest as lao_large, other Chap forecast models:
    "lao_seasonal_median": Input("evaluation", DATA / "lao_seasonal_median_eval.nc"),  # built-in baseline
    "lao_simple_multistep": Input("evaluation", DATA / "lao_simple_multistep_eval.nc"),  # rainfall, mean temperature
    # LIME for one forecast (Bokeo, 1 month ahead), 5 seeds each:
    "xai_minimalist": Input("xai", XAI / "minimalist", dataset=_SUBSET),  # good fit, 2 main drivers
    "xai_multistep": Input("xai", XAI / "multistep", dataset=_BOKEO),  # weak fit, 3 main drivers
    # Edge cases from the same real files with fewer seeds: no main driver is named.
    "xai_multistep_1seed": Input("xai", XAI / "multistep", dataset=_BOKEO, seeds=(0,)),  # single_run
    "xai_multistep_2seeds": Input("xai", XAI / "multistep", dataset=_BOKEO, seeds=(0, 1)),  # too_few_runs
    # The real minimalist files with a declared input list (load_xai's features_used_by_model):
    "xai_minimalist_undeclared_driver": Input(  # rainfall is a main driver the model does not declare
        "xai", XAI / "minimalist", dataset=_SUBSET, features_used_by_model=("mean_temperature",), target="disease_cases"),
    "xai_minimalist_declared_not_covered": Input(  # humidity is declared, but the explanation gives it no weight
        "xai", XAI / "minimalist", dataset=_SUBSET,
        features_used_by_model=("rainfall", "mean_temperature", "mean_relative_humidity"), target="disease_cases"),
    # Synthetic, from the minimalist files (scripts/make_synthetic_xai.py):
    "xai_synthetic_no_main_driver": Input("xai", XAI / "synthetic_no_main_driver", dataset=_SUBSET),  # empty list
    "xai_synthetic_too_few_features": Input("xai", XAI / "synthetic_too_few_features", dataset=_SUBSET),
    # More places and horizon 2 (scripts/run_lime.py). The files hold their own periods, so no dataset:
    "xai_minimalist_savannakhet": Input("xai", XAI / "minimalist_savannakhet"),  # good fit, 2 drivers, both down
    "xai_minimalist_vientiane": Input("xai", XAI / "minimalist_vientiane"),  # good fit, 2 drivers, both down
    "xai_minimalist_bokeo_h2": Input("xai", XAI / "minimalist_bokeo_h2"),  # horizon 2, 1 driver: forecast-period weather
    "xai_multistep_savannakhet": Input("xai", XAI / "multistep_savannakhet"),  # weak fit, old cases up
    "xai_multistep_vientiane_capital": Input("xai", XAI / "multistep_vientiane_capital"),  # good fit, old cases up
    "xai_multistep_bokeo_h2": Input("xai", XAI / "multistep_bokeo_h2"),  # horizon 2, weak fit, 1 driver
}


def inputs_of(result_type: str) -> dict[str, Input]:
    return {name: item for name, item in INPUTS.items() if item.result_type == result_type}


# The evaluation files, for the reference group packs (CLIM-1881), which are evaluation only.
EVALUATION_FILES: dict[str, Path] = {name: item.path for name, item in inputs_of("evaluation").items()}
