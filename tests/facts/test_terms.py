"""The facts use the team's terms, and the text the reader sees says them.

The terms come from chap-core's synced copy of terminology.yaml in
dhis2-chap/user-stories (chap_core.terminology). chap-llm never syncs the file itself.
"""

import re

import pytest
from chap_core.terminology import load_terminology

from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.caveats import CAVEAT_TEXTS, POLICY_STATED_BY_CODE, build_caveats
from chap_llm.facts.terms import TERM_FOR_CAVEAT, TERM_FOR_FIELD, WAITING_FOR_CHAP_CORE_SYNC, term_ids
from chap_llm.prompt import build_prompt
from tests.factories import make_result

TERMS = load_terminology().terms
TERM_IDS = {term["id"] for term in TERMS}


def _fields(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for v in value.values() for key in _fields(v)}
    if isinstance(value, list):
        return {key for v in value for key in _fields(v)}
    return set()


# ── every fact is about a known term ──────────────────────────────────────────


@pytest.mark.parametrize("audience", AUDIENCES)
def test_every_field_in_the_facts_has_a_term_decision(audience):
    fields = _fields(build_evaluation_facts(make_result(), audience))
    missing = sorted(fields - set(TERM_FOR_FIELD))
    assert not missing, f"Add these fields to TERM_FOR_FIELD in chap_llm/facts/terms.py: {missing}"


def test_every_caveat_code_has_a_term_decision():
    assert set(TERM_FOR_CAVEAT) == set(CAVEAT_TEXTS)


def test_every_term_id_is_in_the_team_terminology():
    unknown = sorted(term_ids() - TERM_IDS - WAITING_FOR_CHAP_CORE_SYNC)
    assert not unknown, f"Not in chap_core.terminology: {unknown}"


def test_terms_waiting_for_the_sync_are_removed_once_they_arrive():
    arrived = sorted(WAITING_FOR_CHAP_CORE_SYNC & TERM_IDS)
    assert not arrived, (
        f"chap-core's terminology now has {arrived}: remove them from "
        "WAITING_FOR_CHAP_CORE_SYNC in chap_llm/facts/terms.py"
    )


def test_the_waiting_terms_are_all_used():
    assert WAITING_FOR_CHAP_CORE_SYNC <= term_ids()


# ── the text the reader sees uses the terms ───────────────────────────────────

# Words the team's terms replace in what the reader sees, with the term to use.
REPLACED = {
    r"\balerts?\b": "signal (the team term; alert is chap-core's code name)",
    r"\bthe system\b": "the model",
    r"\b(?:10|25)\s*[-–]\s*(?:90|75)\b": "the 80% band or the 50% band",
    r"\bprediction[- ]intervals?\b": "the 80% band or the 50% band",
    r"\bbaseline years\b": "years of past data (baseline is a baseline model)",
    r"\boutbreak level\b": "outbreak threshold",
}


def _reader_words(text: str) -> str:
    """The text without field names (snake_case) and quoted single words, which name
    codes or words to avoid. Longer quoted text (the headings and section guidance in
    the JSON schema) is what the model copies, so it stays and is checked."""
    return re.sub(r'"[^"\s]*"|\b\w+_\w+\b', " ", text)


def _texts():
    for audience in AUDIENCES:
        system_prompt, _ = build_prompt(build_evaluation_facts(make_result(), audience), audience)
        yield f"system prompt ({audience})", system_prompt
    for code, by_audience in CAVEAT_TEXTS.items():
        for audience, sentence in by_audience.items():
            yield f"caveat {code} ({audience})", sentence
    policy = {"strategy": "percentile", "baseline_years_used": 2, "baseline_years_requested": 5}
    for audience in POLICY_STATED_BY_CODE:
        yield f"policy sentence ({audience})", build_caveats([], audience, alert_policy=policy)[0].text


TEXTS = list(_texts())


@pytest.mark.parametrize("where,text", TEXTS, ids=[where for where, _ in TEXTS])
def test_the_reader_sees_the_team_terms(where, text):
    words = _reader_words(text)
    found = [f"{m.group(0)!r}: say {use}" for pattern, use in REPLACED.items() for m in re.finditer(pattern, words, re.IGNORECASE)]
    assert not found, f"{where}: {found}"


@pytest.mark.parametrize("where,text", TEXTS, ids=[where for where, _ in TEXTS])
def test_the_reader_never_sees_a_name_the_terms_avoid(where, text):
    words = _reader_words(text)
    avoided = [name for term in TERMS for name in term.get("avoid", []) if re.search(rf"\b{re.escape(name)}\b", words)]
    assert not avoided, f"{where} uses names the team avoids: {avoided}"


@pytest.mark.parametrize("text,found", [
    ('The alert_policy and "alert" are code names, but the alerts were late.', ["alerts"]),
    ('{"heading": "Alert reliability", "body": "How often alerts were false alarms."}', ["Alert", "alerts"]),
])
def test_the_check_on_reader_words_catches_an_old_word(text, found):
    words = _reader_words(text)
    assert [m.group(0) for m in re.finditer(r"\balerts?\b", words, re.IGNORECASE)] == found
