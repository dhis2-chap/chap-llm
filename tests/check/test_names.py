"""Tests for step 6 of the output check: no place names that are not in the facts."""

import json

import pytest

from chap_llm.check import check_reply
from chap_llm.check.names import check_names
from chap_llm.check.parse import Explanation
from tests.check.helpers import epidemiologist_sections

FACTS = {
    "audience": "epidemiologist",
    "locations": [{"location": "Bokeo"}, {"location": "Vientiane[prefecture]"}],
    "caveats": [],
}


def body_check(body):
    reply = json.dumps({"summary": "Fine.", "sections": epidemiologist_sections(body)})
    return check_reply(reply, "epidemiologist", FACTS)


def summary_check(summary):
    reply = json.dumps({"summary": summary, "sections": []})
    return check_reply(reply, "decision_maker", FACTS)


def test_names_that_are_in_the_facts_pass():
    result = body_check("Bokeo has a low error. In Vientiane the intervals were too wide.")
    assert result.status == "ok", result.problems


def test_a_name_in_the_middle_of_a_sentence_that_is_not_in_the_facts_fails():
    result = body_check("The error was larger in Luang Prabang than in Bokeo.")
    assert result.status == "failed"
    assert result.problems == ["sections.0.body: a capitalised word that looks like a place name is not in the facts."]


def test_a_name_that_starts_a_sentence_and_is_followed_by_a_verb_fails():
    assert body_check("Phongsaly has a low error.").status == "failed"
    assert body_check("Xieng Khouang had a high error.").status == "failed"


def test_the_problem_does_not_repeat_the_word():
    result = body_check("Phongsaly has a low error.")
    assert "Phongsaly" not in " ".join(result.problems)


def test_the_summary_is_checked_too():
    assert summary_check("Fine in Attapeu.").problems == [
        "summary: a capitalised word that looks like a place name is not in the facts."
    ]


@pytest.mark.parametrize("text", [
    "Sensitivity is high. Specificity cannot be judged.",   # sentence starts that are not names
    "It is stable. This is a backtest. There is one outbreak. Overall has no meaning here.",
    "CRPS and MAE are in the same units. The WHO and Chap use them.",   # acronyms and Chap
    "The evaluation covers March and April.",              # month names
])
def test_ordinary_capitals_are_not_names(text):
    assert body_check(text).status == "ok", body_check(text).problems


@pytest.mark.parametrize("text", [
    "Results showed that forecast error was low.",          # an ordinary word before "showed"
    "Most locations had few cases. Forecasts had a low error.",
    "Key points:\n- Overall the error is low.\n• Overall it is fine.\n* Overall it is stable.",
    "The error is low — Overall it is fine.",           # after a dash
    "It was “Good” overall.",                      # after a curly quote
    "The MAEs and CRPSs are similar.",                      # plural acronyms
    "Bokeo Province had the lowest error.",                 # administrative words
    "The Ministry of Health can use it in each District.",
    "Reports arrive each Monday.",                          # weekdays
    "In Laos the system did well. Viet Nam is not in this evaluation.",  # country names
])
def test_ordinary_words_in_real_replies_are_not_names(text):
    assert body_check(text).status == "ok", body_check(text).problems


def test_a_numbered_list_item_starts_a_sentence():
    """Through check_names alone: the number check reads the 1 in "1)" as a number."""
    explanation = Explanation(summary="Key points: 1) Overall it is stable. (2) Overall it is fine.", sections=[])
    assert check_names(explanation, FACTS) == []


def test_a_name_that_starts_with_an_accented_capital_is_read():
    assert body_check("Outbreaks were rare in Évora.").status == "failed"


def test_an_invented_name_after_a_bullet_is_still_caught():
    assert body_check("Key points:\n- Phongsaly has a low error.").status == "failed"


def test_a_lower_case_name_is_not_checked():
    """Known limit: only capitalised words are read."""
    assert body_check("The error was larger in luang prabang than in Bokeo.").status == "ok"


def test_a_single_word_name_at_the_start_of_a_sentence_without_one_of_the_verbs_is_not_checked():
    """Known limit: every sentence starts with a capital, so these are read only with a verb."""
    assert body_check("Phongsaly appeared only twice.").status == "ok"
