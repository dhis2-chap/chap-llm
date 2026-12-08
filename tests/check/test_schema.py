"""Tests for the reply JSON Schema: it must match the shape that parse_reply checks."""

import pytest

from chap_llm.check.parse import Explanation, Section
from chap_llm.check.schema import explanation_json_schema
from chap_llm.contracts.audience import AUDIENCES, SECTION_HEADINGS


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_schema_requires_the_same_keys_as_the_explanation_model(audience):
    schema = explanation_json_schema(audience)
    assert set(schema["required"]) == set(Explanation.model_fields)
    assert set(schema["properties"]) == set(Explanation.model_fields)
    section = schema["properties"]["sections"]["items"]
    assert set(section["required"]) == set(Section.model_fields)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_no_extra_keys_are_allowed_at_any_level(audience):
    schema = explanation_json_schema(audience)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["sections"]["items"]["additionalProperties"] is False


@pytest.mark.parametrize("audience,headings", SECTION_HEADINGS.items())
def test_headings_are_limited_to_the_ones_for_the_audience(audience, headings):
    heading = explanation_json_schema(audience)["properties"]["sections"]["items"]["properties"]["heading"]
    if headings:
        assert heading["enum"] == list(headings)
    else:
        assert "enum" not in heading  # the decision maker has no sections; the check enforces an empty list


def test_the_schema_uses_no_length_or_count_limits():
    """Claude's structured outputs and the grammar servers do not all accept them."""
    text = str(explanation_json_schema("epidemiologist"))
    for word in ("minLength", "maxLength", "minItems", "maxItems", "pattern", "minimum", "maximum"):
        assert word not in text


def test_an_unknown_audience_is_rejected():
    with pytest.raises(ValueError):
        explanation_json_schema("journalist")
