"""Shared fixtures. The example data lives in a sibling chap-core clone; tests that
need it are skipped (not errored) when it is missing."""

from pathlib import Path

import pandas as pd
import pytest

from chap_llm.adapter.evaluation import load_evaluation

CHAP_CORE = Path(__file__).parent.parent.parent / "chap-core"


def _require(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"chap-core example data not found: {path}")
    return path


@pytest.fixture(scope="session")
def laos_evaluation():
    """EvaluationResult from the Laos malaria backtest (eval.nc)."""
    return load_evaluation(_require(CHAP_CORE / "eval.nc"))


@pytest.fixture(scope="session")
def laos_metrics_row():
    """Reference global metrics for the same backtest (metrics.csv, first row)."""
    return pd.read_csv(_require(CHAP_CORE / "metrics.csv")).iloc[0]
