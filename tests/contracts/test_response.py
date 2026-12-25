"""The response contract: what every LLM endpoint returns."""

import pytest
from pydantic import ValidationError

from chap_llm.contracts.response import ExplanationResponse

RESPONSE = dict(
    audience="decision_maker",
    result_type="evaluation",
    status="ok",
    explanation={"summary": "Fine.", "sections": [], "caveats": []},
    source_facts={"audience": "decision_maker", "result_type": "evaluation"},
)


def test_chart_data_may_be_missing():
    assert ExplanationResponse(**RESPONSE).chart_data is None


def test_the_schema_version_marks_the_status_fields():
    assert ExplanationResponse(**RESPONSE).schema_version == "0.2"


def test_a_response_that_is_not_ok_has_no_explanation_by_default():
    response = ExplanationResponse(**RESPONSE | {"status": "failed", "explanation": None})
    assert response.explanation is None and response.problems == []


def test_an_unknown_status_is_rejected():
    with pytest.raises(ValidationError):
        ExplanationResponse(**RESPONSE | {"status": "maybe"})


@pytest.mark.parametrize("field,value", [("audience", "journalist"), ("result_type", "lime")])
def test_an_unknown_audience_or_result_type_is_rejected(field, value):
    with pytest.raises(ValidationError):
        ExplanationResponse(**RESPONSE | {field: value})
