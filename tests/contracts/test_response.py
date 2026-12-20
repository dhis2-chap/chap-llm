"""The response contract: what every LLM endpoint returns."""

import pytest
from pydantic import ValidationError

from chap_llm.contracts.response import ExplanationResponse

RESPONSE = dict(
    audience="decision_maker",
    result_type="evaluation",
    explanation={"summary": "Fine.", "sections": [], "caveats": []},
    source_facts={"audience": "decision_maker", "result_type": "evaluation"},
)


def test_chart_data_may_be_missing():
    assert ExplanationResponse(**RESPONSE).chart_data is None


def test_the_schema_version_marks_caveats_as_a_list():
    assert ExplanationResponse(**RESPONSE).schema_version == "0.1"


@pytest.mark.parametrize("field,value", [("audience", "journalist"), ("result_type", "lime")])
def test_an_unknown_audience_or_result_type_is_rejected(field, value):
    with pytest.raises(ValidationError):
        ExplanationResponse(**RESPONSE | {field: value})
