"""Shared fixtures. The Laos example data is committed in tests/data/ (see its README)."""

from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def laos_evaluation():
    """EvaluationResult from the Laos malaria backtest (eval.nc)."""
    # Imported here, not at module level: reading eval.nc needs chap_core installed,
    # and the tests that do not use this fixture should not need it.
    from chap_llm.adapter.evaluation import load_evaluation

    return load_evaluation(DATA / "eval.nc")


@pytest.fixture(scope="session")
def laos_metrics_row():
    """Reference global metrics for the same backtest (metrics.csv, first row)."""
    return pd.read_csv(DATA / "metrics.csv").iloc[0]
