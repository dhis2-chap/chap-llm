"""Tests for the reply JSON Schema: it must match the shape that parse_reply checks."""

import pytest

from chap_llm.check.parse import Explanation, Section
from chap_llm.check.schema import explanation_json_schema
from chap_llm.contracts.audience import AUDIENCES, SECTION_HEADINGS


WITH_SECTIONS = [audience for audience in AUDIENCES if SECTION_HEADINGS["evaluation"][audience]]


@pytest.mark.parametrize("audience", WITH_SECTIONS)
def test_the_schema_requires_the_same_keys_as_the_explanation_model(audience):
    schema = explanation_json_schema(audience)
    assert set(schema["required"]) == set(Explanation.model_fields)
    assert set(schema["properties"]) == set(Explanation.model_fields)
    section = schema["properties"]["sections"]["items"]
    assert set(section["required"]) == set(Section.model_fields)


def test_the_decision_maker_schema_has_only_a_summary():
    """It must return no sections, and the schema cannot say "an empty list" (no count limits)."""
    schema = explanation_json_schema("decision_maker")
    assert schema["properties"] == {"summary": {"type": "string"}}
    assert schema["required"] == ["summary"]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("audience", WITH_SECTIONS)
def test_no_extra_keys_are_allowed_at_any_level(audience):
    schema = explanation_json_schema(audience)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["sections"]["items"]["additionalProperties"] is False


@pytest.mark.parametrize("audience", WITH_SECTIONS)
def test_headings_are_limited_to_the_ones_for_the_audience(audience):
    heading = explanation_json_schema(audience)["properties"]["sections"]["items"]["properties"]["heading"]
    assert heading["enum"] == list(SECTION_HEADINGS["evaluation"][audience])


def test_the_schema_uses_no_length_or_count_limits():
    """Claude's structured outputs and the grammar servers do not all accept them."""
    text = str(explanation_json_schema("epidemiologist"))
    for word in ("minLength", "maxLength", "minItems", "maxItems", "pattern", "minimum", "maximum"):
        assert word not in text


def test_an_unknown_audience_is_rejected():
    with pytest.raises(ValueError):
        explanation_json_schema("journalist")
