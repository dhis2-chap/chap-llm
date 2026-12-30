"""Tests for the three XAI system prompts.

``build_prompt`` for xai needs the facts lane's caveat codes (``facts/xai/caveats.py``)
to validate the facts, so until they are registered the prompts are read from the
registry, and the ``build_prompt`` tests are skipped.
"""

import json
import re

import pytest

from chap_llm.contracts.audience import AUDIENCES, SECTION_HEADINGS
from chap_llm.facts.caveats import CAVEAT_MODULES
from chap_llm.prompt import build_prompt
from chap_llm.prompt.builder import SYSTEM_PROMPTS
from tests.check.xai.sample_facts import EXAMPLES, xai_facts
from chap_llm.facts.xai.caveats import CAVEAT_TEXTS
from tests.facts.test_terms import REPLACED, TERMS

# Every caveat code the facts layer has a sentence for, so a new code cannot be missed.
CAVEAT_CODES = sorted(CAVEAT_TEXTS)


def system(audience: str) -> str:
    return SYSTEM_PROMPTS[("xai", audience)]


def flat(text: str) -> str:
    """The rules wrap over several lines."""
    return " ".join(text.split())


@pytest.mark.parametrize("audience", AUDIENCES)
def test_every_audience_has_an_xai_prompt(audience):
    assert ("xai", audience) in SYSTEM_PROMPTS


def test_the_prompts_differ_per_audience_and_from_evaluation():
    prompts = {system(a) for a in AUDIENCES} | {SYSTEM_PROMPTS[("evaluation", a)] for a in AUDIENCES}
    assert len(prompts) == 6


@pytest.mark.parametrize("audience,headings", SECTION_HEADINGS["xai"].items())
def test_the_prompt_defines_the_audience_sections(audience, headings):
    found = re.findall(r'"heading": "([^"]+)"', system(audience))
    assert tuple(found) == headings  # the prompt and the output check share SECTION_HEADINGS


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_states_the_core_rules(audience):
    text = flat(system(audience))
    assert "Return only valid JSON" in text
    assert "Use only numbers that appear in the facts" in text
    assert "Never name an input that is not in the facts" in text
    assert "Never reverse a direction, and never give a direction to any other input" in text
    assert "not what causes outbreaks" in text
    assert "Never write a weight, a coefficient or a score for an input" in text
    assert "Do not count the main drivers" in text
    assert "If main_drivers is an empty list, say that the explanation could not show" in text
    assert "If main_drivers is null, nothing was judged" in text
    assert "declared_by_model null means it is not known" in text
    assert "It does not mean that more of the input gives more cases" in text
    assert '"summary":' in text and '"sections":' in text
    assert '"caveats":' not in text  # code writes the caveats, the schema has no such key


# The first XAI run (2026-12-25) found writers copying prompt text where it did not apply.
COPY_ERROR_RULES = [
    "A count (n_unreliable_inputs, n_unreliable) that is null means not judged, never zero or none",
    "do not mention inputs without a reliable effect at all",
    "Do not say that the model relied on no input, or on several inputs",
    "Call the explanation partial only when surrogate_fit.status is weak, never for another reason",
    "never call the explanation reliable, trustworthy, accurate, full or complete, whatever the fit",
    "If the fit is good, all it means is that the simple summary closely matched what the model did around this forecast",
    "Never put a level word such as higher, lower, more, less, warmer or wetter before an input",
    "Do not say whether the forecast is an increase or a decrease",
    "if main_drivers is empty, say instead that no input clearly drove this forecast",
    "if it is null, that the explanation cannot say which inputs mattered most",
]


@pytest.mark.parametrize("rule", COPY_ERROR_RULES)
@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_states_the_rules_against_copied_text(audience, rule):
    assert rule in flat(system(audience))


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_holds_no_example_period(audience):
    # A writer copied the example period "cases in 2001-01 to 2002-06" as a driver.
    assert not re.search(r"\b\d{4}-\d{2}\b", system(audience))


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_asks_for_partial_and_directions_only_when_they_apply(audience):
    text = flat(system(audience))
    assert "full or only partial" not in text
    assert "null or empty" not in text  # an empty list was judged, null was not: never one wording for both
    for match in re.finditer(r"[^;]*explanation is (?:only )?partial", text):
        assert re.search(r"weak", match.group(0)), match.group(0)
    for match in re.finditer(r"[^;]*directions, not (?:their )?sizes", text):
        assert "only if there are main drivers" in match.group(0), match.group(0)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_every_caveat_code_is_defined_in_the_prompt(audience):
    assert [code for code in CAVEAT_CODES if code not in system(audience)] == []


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_explains_declared_by_model(audience):
    assert "declared_by_model" in system(audience)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_contains_no_facts_from_a_forecast(audience):
    text = system(audience)
    for example in EXAMPLES:
        facts = xai_facts(example, audience)
        assert facts["model"]["name"] not in text
        assert facts["forecast"]["location"] not in text
        for driver in facts["main_drivers"] or []:
            if re.search(r"\d", driver["name"]):  # a period: plain input words are in the rules
                assert driver["name"] not in text
    assert not re.search(r"\b0\.\d{2,}\b", text)  # no R² or weight values


# What each audience is told about the fields only it has, and the method words.
AUDIENCE_RULES = {
    "Give the number of runs (n_seeds) and the R² exactly as in the facts": {"epidemiologist"},
    "surrogate_fit.r2": {"epidemiologist"},
    "unreliable_features: their names": {"epidemiologist"},
    "n_unreliable: how many inputs, or periods": {"epidemiologist"},
    'Say how many runs were compared, using n_seeds as given': {"district_health_officer"},
    "If the fit is weak, say plainly that the explanation is only partial": {"district_health_officer"},
    "Do not mention R², LIME, surrogate models": {"district_health_officer"},
    "Never name technical methods or measures such as LIME, R² or surrogate models": {"decision_maker"},
    "the summary is at most three sentences": {"decision_maker"},
}


@pytest.mark.parametrize("rule", AUDIENCE_RULES)
@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_audience_rules_reach_the_right_audiences(audience, rule):
    assert (rule in flat(system(audience))) == (audience in AUDIENCE_RULES[rule])


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_decision_maker_gets_an_explanation_too(audience):
    """All three audiences are told to name the drivers, their direction and how far to trust them."""
    text = flat(system(audience))
    assert "Name every main driver" in text and "pushed this forecast up" in text


# ── the team's terms (the same rules as tests/facts/test_terms.py) ────────────

def reader_words(text: str) -> str:
    """The text without field names (snake_case) and quoted single words, as in test_terms."""
    return re.sub(r'"[^"\s]*"|\b\w+_\w+\b', " ", text)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_uses_the_team_terms(audience):
    words = reader_words(system(audience))
    found = [m.group(0) for pattern in REPLACED for m in re.finditer(pattern, words, re.IGNORECASE)]
    assert found == []


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_prompt_never_uses_a_name_the_terms_avoid(audience):
    words = reader_words(system(audience))
    avoided = [name for term in TERMS for name in term.get("avoid", []) if re.search(rf"\b{re.escape(name)}\b", words)]
    assert avoided == []


# ── build_prompt, once the facts lane registers its caveat codes ──────────────

@pytest.mark.skipif("xai" not in CAVEAT_MODULES, reason="facts/xai/caveats.py is not registered yet (facts lane)")
@pytest.mark.parametrize("example", EXAMPLES)
@pytest.mark.parametrize("audience", AUDIENCES)
def test_build_prompt_gives_the_xai_prompt_and_the_facts(audience, example):
    facts = xai_facts(example, audience)
    system_prompt, user_prompt = build_prompt(facts, audience, result_type="xai")
    assert system_prompt == system(audience)
    assert json.loads(user_prompt.removeprefix("Facts:\n")) == facts


@pytest.mark.skipif("xai" not in CAVEAT_MODULES, reason="facts/xai/caveats.py is not registered yet (facts lane)")
def test_build_prompt_rejects_evaluation_facts_for_xai():
    facts = xai_facts("minimalist") | {"result_type": "evaluation"}
    with pytest.raises(ValueError):
        build_prompt(facts, "epidemiologist", result_type="xai")


@pytest.mark.skipif("xai" in CAVEAT_MODULES, reason="the facts lane's caveat codes are registered")
def test_build_prompt_waits_for_the_facts_lane():
    with pytest.raises(NotImplementedError, match="'xai' result type is not built yet"):
        build_prompt(xai_facts("minimalist"), "epidemiologist", result_type="xai")


def test_the_decision_maker_says_the_runs_agreed_only_with_drivers():
    assert "otherwise do not say the runs agreed" in flat(system("decision_maker"))
