"""Shared fixtures. The Laos example data is committed in tests/data/ (see its README)."""

from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def laos_evaluation():
    """EvaluationResult from the small Laos dengue backtest (eval.nc)."""
    # Imported here, not at module level: reading eval.nc needs chap_core installed,
    # and the tests that do not use this fixture should not need it.
    from chap_llm.adapter.evaluation import load_evaluation

    return load_evaluation(DATA / "eval.nc")


@pytest.fixture(scope="session")
def lao_large_evaluation():
    """EvaluationResult from the larger Lao dengue backtest (lao_naive_eval.nc): 16 provinces,
    24 splits, 3 horizons, outbreaks and non-outbreaks. See tests/data/README.md."""
    from chap_llm.adapter.evaluation import load_evaluation

    return load_evaluation(DATA / "lao_naive_eval.nc")


@pytest.fixture(scope="session")
def laos_metrics_row():
    """Reference global metrics for the same backtest (metrics.csv, first row)."""
    return pd.read_csv(DATA / "metrics.csv").iloc[0]


@pytest.fixture(scope="session")
def lao_seasonal_median_evaluation():
    """The same Lao data and backtest as lao_naive_eval.nc, with Chap's built-in seasonal
    median baseline. See tests/data/README.md."""
    from chap_llm.adapter.evaluation import load_evaluation

    return load_evaluation(DATA / "lao_seasonal_median_eval.nc")


@pytest.fixture(scope="session")
def lao_simple_multistep_evaluation():
    """The same Lao data and backtest as lao_naive_eval.nc, with the Model Marketplace's
    Simple Multistep model using rainfall and mean temperature. See tests/data/README.md."""
    from chap_llm.adapter.evaluation import load_evaluation

    return load_evaluation(DATA / "lao_simple_multistep_eval.nc")
