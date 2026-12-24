"""The eval inputs (evals/inputs.py)."""

from chap_llm.llm.example_data import is_approved_example
from evals.inputs import APPROVED_LIST, INPUTS


def test_every_file_an_input_reads_is_an_approved_example():
    """Claude may be a writer or judge only on approved example data (privacy rule)."""
    for name, item in INPUTS.items():
        for path in item.files():
            assert is_approved_example(path, APPROVED_LIST), (name, path.name)


def test_the_forecast_models_are_inputs():
    assert {"lao_large", "lao_seasonal_median", "lao_simple_multistep"} <= set(INPUTS)
