"""The result type: always set by the caller, and a type that is not built fails clearly."""

import pytest

from chap_llm.check import check_reply
from chap_llm.check.parse import parse_reply
from chap_llm.check.schema import explanation_json_schema
from chap_llm.contracts.result_type import RESULT_TYPES, validate_result_type
from chap_llm.check.checker import CHECK_STEPS
from chap_llm.contracts.audience import AUDIENCES, SECTION_HEADINGS
from chap_llm.facts.caveats import CAVEAT_MODULES, build_caveats
from chap_llm.prompt import build_prompt
from chap_llm.prompt.builder import SYSTEM_PROMPTS

# The result types each entry point has, from the registries it reads. A lane registers
# its type in one registry at a time, so each entry point is checked on its own.
# build_prompt is called below for the epidemiologist, so it counts as built once that
# prompt is registered; test_a_result_type_with_prompts_has_one_for_every_audience checks the rest.
BUILT = {
    "build_prompt": {rt for rt, audience in SYSTEM_PROMPTS if audience == "epidemiologist"} & set(CAVEAT_MODULES),
    "check_reply": set(CHECK_STEPS) & set(CAVEAT_MODULES) & set(SECTION_HEADINGS),
    "parse_reply": set(SECTION_HEADINGS),
    "explanation_json_schema": set(SECTION_HEADINGS),
    "build_caveats": set(CAVEAT_MODULES),
}
NOT_BUILT = [(entry_point, rt) for entry_point, built in BUILT.items() for rt in RESULT_TYPES if rt not in built]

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


def test_every_entry_point_is_checked():
    assert set(BUILT) == set(ENTRY_POINTS)


@pytest.mark.parametrize("result_type", sorted({rt for rt, _ in SYSTEM_PROMPTS}))
def test_a_result_type_with_prompts_has_one_for_every_audience(result_type):
    missing = [audience for audience in AUDIENCES if (result_type, audience) not in SYSTEM_PROMPTS]
    assert not missing, f"{result_type} has no prompt for {missing}"


@pytest.mark.parametrize("entry_point,result_type", NOT_BUILT)
def test_a_result_type_that_is_not_built_raises_a_clear_error(entry_point, result_type):
    with pytest.raises(NotImplementedError, match=f"'{result_type}' result type is not built yet"):
        ENTRY_POINTS[entry_point](result_type)


def test_facts_of_another_result_type_are_not_checked():
    facts = {"result_type": "xai", "caveats": []}
    with pytest.raises(ValueError, match="Expected evaluation facts, got 'xai'"):
        check_reply('{"summary": "Fine.", "sections": []}', "decision_maker", facts)
