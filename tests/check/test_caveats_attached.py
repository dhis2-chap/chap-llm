"""The caveats are written by code. The reply must not have them, and a good reply gets them attached."""

import json
from pathlib import Path

import pytest

from chap_llm.check import check_reply
from chap_llm.facts.caveats import CAVEAT_TEXTS, Caveat
from chap_llm.prompt import build_prompt
from tests.check.helpers import epidemiologist_sections

DATA = Path(__file__).parent / "data"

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


def test_a_code_only_caveat_reaches_the_reader_but_not_the_llm():
    facts = {**FACTS, "result_type": "evaluation", "caveats_code_only": ["short_baseline"]}
    result = check_reply(good_reply(), "epidemiologist", facts)
    assert [c.code for c in result.caveats] == ["backtest_only", "few_splits", "short_baseline"]
    without = {key: value for key, value in facts.items() if key != "caveats_code_only"}
    assert build_prompt(facts, "epidemiologist") == build_prompt(without, "epidemiologist")


def test_a_bad_code_only_caveat_stops_the_run_before_the_llm_call():
    facts = {**FACTS, "result_type": "evaluation", "caveats_code_only": ["no_such_code"]}
    with pytest.raises(ValueError, match="no_such_code"):
        build_prompt(facts, "epidemiologist")


@pytest.mark.parametrize("codes", [["no_such_code"], "backtest_only", [{"code": "backtest_only"}]])
def test_bad_caveat_codes_in_the_facts_raise_even_when_the_reply_is_broken(codes):
    """The facts come from code, so bad codes are a bug: raise, whatever the reply is."""
    for reply in (good_reply(), "not json"):
        with pytest.raises(ValueError):
            check_reply(reply, "epidemiologist", {"caveats": codes})


# ── the decision maker: code states the alert policy ──────────────────────────

POLICY = {"strategy": "percentile", "baseline_years_requested": 5, "baseline_years_used": 2}


def test_a_decision_maker_reply_does_not_have_to_state_the_alert_policy():
    facts = {"caveats": ["short_baseline"], "outbreak_detection": {"alert_policy": POLICY}}
    result = check_reply(json.dumps({"summary": "Fine.", "sections": []}), "decision_maker", facts)
    assert result.status == "ok", result.problems
    assert [c.code for c in result.caveats] == ["alert_policy"]  # it replaces short_baseline


def test_other_audiences_still_have_to_state_it():
    facts = {"caveats": [], "outbreak_detection": {"alert_policy": POLICY}}
    assert check_reply(good_reply(), "epidemiologist", facts).status == "failed"


def test_real_decision_maker_replies_pass_with_the_laos_facts(laos_evaluation):
    from chap_llm.facts import build_evaluation_facts

    facts = build_evaluation_facts(laos_evaluation, "decision_maker")
    for name in ("claude_decision_maker.json", "qwen_decision_maker_valid.json"):
        result = check_reply((DATA / name).read_text(), "decision_maker", facts)
        assert result.status == "ok", (name, result.problems)
        assert result.caveats[0].code == "alert_policy"
