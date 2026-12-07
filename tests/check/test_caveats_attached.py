"""The caveats are written by code. The reply must not have them, and a good reply gets them attached."""

import json

import pytest

from chap_llm.check import check_reply
from chap_llm.facts.caveats import CAVEAT_TEXTS, Caveat
from tests.check.helpers import epidemiologist_sections

FACTS = {"audience": "epidemiologist", "caveats": ["backtest_only", "few_splits"]}


def good_reply(**extra):
    return json.dumps({"summary": "Fine.", "sections": epidemiologist_sections("Fine."), **extra})


def test_a_good_reply_gets_the_caveats_for_the_codes_in_the_facts_and_the_audience():
    result = check_reply(good_reply(), "epidemiologist", FACTS)
    assert result.status == "ok", result.problems
    assert result.caveats == [
        Caveat(code="backtest_only", text=CAVEAT_TEXTS["backtest_only"]["epidemiologist"]),
        Caveat(code="few_splits", text=CAVEAT_TEXTS["few_splits"]["epidemiologist"]),
    ]


def test_the_caveats_follow_the_audience():
    reply = json.dumps({"summary": "Fine.", "sections": []})
    result = check_reply(reply, "decision_maker", {**FACTS, "audience": "decision_maker"})
    assert [c.text for c in result.caveats] == [
        CAVEAT_TEXTS["backtest_only"]["decision_maker"],
        CAVEAT_TEXTS["few_splits"]["decision_maker"],
    ]


def test_no_codes_in_the_facts_gives_an_empty_list():
    result = check_reply(good_reply(), "epidemiologist", {"caveats": []})
    assert result.status == "ok" and result.caveats == []


def test_a_reply_that_still_writes_caveats_fails():
    result = check_reply(good_reply(caveats="Some limits."), "epidemiologist", FACTS)
    assert result.status == "failed"
    assert result.problems == ["reply: unexpected key."]


def test_a_failed_reply_has_no_caveats():
    result = check_reply("not json", "epidemiologist", FACTS)
    assert result.status == "failed" and result.caveats == []


def test_the_caveats_are_in_the_model_dump_of_a_good_reply():
    ok = check_reply(good_reply(), "epidemiologist", FACTS)
    assert [c["code"] for c in ok.model_dump()["caveats"]] == ["backtest_only", "few_splits"]


def test_a_caveat_code_that_the_facts_layer_does_not_know_raises():
    with pytest.raises(ValueError, match="no_such_code"):
        check_reply(good_reply(), "epidemiologist", {"caveats": ["no_such_code"]})
