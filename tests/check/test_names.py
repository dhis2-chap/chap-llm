"""Tests for step 6 of the output check: no invented place names.

Names are found with spaCy's entity recogniser, then compared with the facts.
"""

import json

import pytest

from chap_llm.check import check_reply
from chap_llm.check.names import check_names, load_name_model
from chap_llm.check.parse import Explanation
from tests.check.helpers import epidemiologist_sections

FACTS = {
    "audience": "epidemiologist",
    "locations": [{"location": "Bokeo"}, {"location": "Vientiane[prefecture]"}],
    "accuracy": {"crps": 4.211},
    "caveats": [],
}

PROBLEM = "sections.0.body: a capitalised word that looks like a place name is not in the facts."


def body_check(body):
    reply = json.dumps({"summary": "Fine.", "sections": epidemiologist_sections(body)})
    return check_reply(reply, "epidemiologist", FACTS)


def names(text):
    return check_names(Explanation(summary=text, sections=[]), FACTS)


# ── caught: an invented name ──────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "The error was larger in Luang Prabang than in Bokeo.",     # after "in"
    "The error was larger in the Phongsaly district.",          # "in the ..."
    "Bokeo did better than Attapeu.",                           # after "than"
    "Outbreaks were rare in Évora.",                            # an accented capital
    "Errors were high in Southern Province.",                   # a direction word needs a real place after it
    "Errors were low in Northern Phongsaly.",
    "Errors were low in Southern Bokeo Xaisomboun.",            # every word after a direction is checked
    "Bokeo did better than ATTAPEU.",                           # capitals: only short words are acronyms
])
def test_a_name_after_a_place_word_fails(text):
    assert body_check(text).problems == [PROBLEM]


@pytest.mark.parametrize("text", ["Bokeo and Phongsaly had low errors.", "Bokeo, Phongsaly and Vientiane were checked."])
def test_a_name_listed_next_to_a_known_location_fails(text):
    assert body_check(text).problems == [PROBLEM]


@pytest.mark.parametrize("text", [
    "Phongsaly has CRPS 4.211.",
    "Error differs by location: Luang Prabang has CRPS 4.211.",
    "Key points:\n- Xieng Khouang had CRPS 4.211.",
    "Bokeo is fine, Phongsaly has CRPS 4.211.",
])
def test_a_name_that_starts_a_clause_before_a_verb_in_a_sentence_with_a_number_fails(text):
    assert body_check(text).problems == [PROBLEM]


@pytest.mark.parametrize("text", [
    "Phongsaly appeared only twice.",
    "Phongsaly has a low error.",
    "Sekong recorded the most outbreaks.",
])
def test_a_name_in_any_position_fails(text):
    assert body_check(text).problems == [PROBLEM]


def test_the_summary_is_checked_too_and_the_problem_does_not_repeat_the_word():
    reply = json.dumps({"summary": "Fine in Attapeu.", "sections": []})
    problems = check_reply(reply, "decision_maker", FACTS).problems
    assert problems == ["summary: a capitalised word that looks like a place name is not in the facts."]
    assert "Attapeu" not in problems[0]


# ── not names: ordinary capitals (the false alarms found in three reviews) ─────

@pytest.mark.parametrize("text", [
    "Bokeo has CRPS 4.211. In Vientiane the intervals were too wide.",   # known names
    "Results showed that forecast error was low.",
    "Precision has improved. Forecasts had a low error.",               # verb but no number
    "Only Bokeo had CRPS 4.211.",                                       # an ordinary word before a known name
    "The Continuous Ranked Probability Score was low.",                 # a metric in Title Case
    "## Key Findings\nIt is fine. (Note: it is a backtest.)",
    'He said "Fine." Overall it is ok. It was “Good” overall.',
    "The MAEs and CRPS are in the same units. The WHO and Chap use them.",
    "Bokeo Province had the lowest error in each District.",            # administrative words
    "The evaluation covers March, and reports arrive in May on Monday.",  # months and weekdays
    "In Laos the system did well. It was not tested in Viet Nam.",       # whole country names
    "It has a CRPS of 4.211. This had 5 alerts. Performance reached 0.8 overall.",
    "The results are for the Lao People's Democratic Republic. Errors were low in Lao provinces.",
    "See the table in Section 2. Results in English follow.",
    "The Ministry of Health can use it.",
    "Malaria cases rose. The Bayesian model was used. Gaussian intervals were used.",  # subject words
    "The Laotian health ministry can act.",                             # a nationality word
    "Savannakhet looked fine, as did Vientiane Capital.",               # an official name
    "In Bokeo, Sensitivity had improved. In Bokeo, Coverage had dropped.",  # metric words not in these facts
    "Bokeo had CRPS 4.211 in the Rainy Season.",                         # seasons
    "Bokeo had the lowest error, as reported to the Ministry of Public Health.",
    "Errors were higher in Northern Laos. Errors were low in Southeast Asia.",  # directions and regions
    "Errors were low in Southern Bokeo.",                                # a direction before a known location
    "Errors were higher in the North. Errors were lower in the South than in Bokeo.",  # directions alone
    "Malaria has a low error.",                                          # an organisation label before a verb
    "Errors were low in the Greater Mekong Subregion. The Mekong River region had low errors.",
])
def test_ordinary_capitals_are_not_names(text):
    assert names(text) == []


# ── known limits ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "The error was larger in luang prabang than in Bokeo.",   # lower case
    "Houaphanh and Bokeo had similar errors.",                 # the model finds no entity here
    "Vientiane Province has CRPS 4.211.",                      # a different real place made of known words
    "Thailand has CRPS 4.211.",                                # any country is allowed: the facts have no country
    "Bokeo did better than XAMNE.",                            # a name in capitals of 5 letters or fewer
    "ATTAPEU has CRPS 4.211.",                                 # the model finds no entity in capitals here
    "Errors were highest along the Bokeo-Phongsaly border.",   # inside a hyphenated word
])
def test_known_limits_pass(text):
    assert names(text) == []


def test_a_missing_model_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="no_such_model.*install"):
        load_name_model("no_such_model")
