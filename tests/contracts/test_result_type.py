"""The result type: always set by the caller, and a type that is not built fails clearly."""

import pytest

from chap_llm.check import check_reply
from chap_llm.check.parse import parse_reply
from chap_llm.check.schema import explanation_json_schema
from chap_llm.contracts.result_type import RESULT_TYPES, validate_result_type
from chap_llm.facts.caveats import build_caveats
from chap_llm.prompt import build_prompt

# The result types with nothing registered yet. A lane that builds one removes it here.
NOT_BUILT = ["xai", "alarm"]

ENTRY_POINTS = {
    "build_prompt": lambda rt: build_prompt(
        {"audience": "epidemiologist", "result_type": rt, "caveats": []}, "epidemiologist", result_type=rt
    ),
    "check_reply": lambda rt: check_reply('{"summary": "Fine.", "sections": []}', "epidemiologist", {"caveats": []}, result_type=rt),
    "parse_reply": lambda rt: parse_reply('{"summary": "Fine.", "sections": []}', "epidemiologist", result_type=rt),
    "explanation_json_schema": lambda rt: explanation_json_schema("epidemiologist", result_type=rt),
    "build_caveats": lambda rt: build_caveats([], "epidemiologist", result_type=rt),
}


def test_an_unknown_result_type_raises():
    with pytest.raises(ValueError, match="Unknown result type 'lime'"):
        validate_result_type("lime")


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("result_type", NOT_BUILT)
def test_a_result_type_that_is_not_built_raises_a_clear_error(result_type, entry_point):
    with pytest.raises(NotImplementedError, match=f"'{result_type}' result type is not built yet"):
        ENTRY_POINTS[entry_point](result_type)


def test_facts_of_another_result_type_are_not_checked():
    facts = {"result_type": "xai", "caveats": []}
    with pytest.raises(ValueError, match="Expected evaluation facts, got 'xai'"):
        check_reply('{"summary": "Fine.", "sections": []}', "decision_maker", facts)
