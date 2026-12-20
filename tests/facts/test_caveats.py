"""The caveat sentences: written by code, one per caveat code and audience.

The LLM does not write caveats. The facts layer lists the codes that apply, and
build_caveats turns them into fixed sentences for the audience.
"""

import re

import pytest

from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.caveats import (
    ALERT_POLICY_CODE,
    CAVEAT_MODULES,
    CAVEAT_TEXTS,
    POLICY_STATED_BY_CODE,
    Caveat,
    build_caveats,
    validate_caveat_codes,
)
from tests.factories import make_result

# One scenario per code that the facts layer can emit (see the same list in tests/prompt/evaluation).
SCENARIOS = [
    dict(),
    dict(baseline_used=2, version=None),
    dict(tp=0, fn=0),                    # no_outbreaks
    dict(tp=2, fp=1, fn=1, tn=20),       # few_outbreaks
    dict(tn=0, fp=0),                    # no_non_outbreaks
    dict(tp=6, fp=1, fn=0, tn=2),        # few_non_outbreaks
    dict(n_evaluated=5, n_splits=1),     # small_evaluation_sample, few_splits
    dict(global_kw={"crps_norm": None}),  # accuracy_unclassified
]


def emitted_codes() -> set[str]:
    codes: set[str] = set()
    for kw in SCENARIOS:
        codes |= set(build_evaluation_facts(make_result(**kw), "epidemiologist")["caveats"])
    return codes


@pytest.mark.parametrize("result_type", CAVEAT_MODULES)
def test_every_code_has_a_sentence_for_every_audience(result_type):
    for code, by_audience in CAVEAT_MODULES[result_type].CAVEAT_TEXTS.items():
        assert set(by_audience) == set(AUDIENCES), (result_type, code)


def test_the_evaluation_codes_with_a_sentence_are_the_codes_the_facts_layer_can_emit():
    codes = emitted_codes()
    assert len(codes) >= 11, codes
    assert set(CAVEAT_TEXTS) == codes


@pytest.mark.parametrize("result_type", CAVEAT_MODULES)
@pytest.mark.parametrize("audience", AUDIENCES)
def test_sentences_are_plain_text_without_digits_or_code_words(audience, result_type):
    for code, by_audience in CAVEAT_MODULES[result_type].CAVEAT_TEXTS.items():
        text = by_audience[audience]
        assert text.strip() == text and text.endswith("."), (result_type, code, audience)
        assert not re.search(r"\d|_", text), (result_type, code, audience)


@pytest.mark.parametrize("result_type", CAVEAT_MODULES)
def test_a_sentence_differs_between_audiences_for_at_least_one_code(result_type):
    """The point of choosing the sentence by audience: not every audience gets the same text."""
    assert any(len(set(by_audience.values())) > 1 for by_audience in CAVEAT_MODULES[result_type].CAVEAT_TEXTS.values())


@pytest.mark.parametrize("audience", AUDIENCES)
def test_build_caveats_returns_code_and_text_in_the_order_of_the_codes(audience):
    caveats = build_caveats(["short_baseline", "backtest_only"], audience)
    assert caveats == [
        Caveat(code="short_baseline", text=CAVEAT_TEXTS["short_baseline"][audience]),
        Caveat(code="backtest_only", text=CAVEAT_TEXTS["backtest_only"][audience]),
    ]


def test_no_codes_gives_an_empty_list():
    assert build_caveats([], "decision_maker") == []


def test_an_unknown_code_raises():
    with pytest.raises(ValueError, match="no_such_code"):
        build_caveats(["no_such_code"], "epidemiologist")


def test_an_unknown_audience_raises():
    with pytest.raises(ValueError):
        build_caveats(["backtest_only"], "journalist")


@pytest.mark.parametrize("codes", ["backtest_only", [{"code": "backtest_only"}], [None]])
def test_codes_that_are_not_a_list_of_strings_raise_a_clear_error(codes):
    with pytest.raises(ValueError, match="list of caveat codes"):
        validate_caveat_codes(codes)


# ── the alert policy sentence: written by code for the decision maker ────────

SHORT = {"strategy": "percentile", "baseline_years_requested": 5, "baseline_years_used": 2}
FULL = {"strategy": "percentile", "baseline_years_requested": 5, "baseline_years_used": 5}


def policy_facts(policy):
    """Facts with this signal policy, where the evaluation facts keep it."""
    return {"outbreak_detection": {"alert_policy": policy}}


def test_the_decision_maker_gets_the_policy_sentence_first():
    caveats = build_caveats(["backtest_only"], "decision_maker", facts=policy_facts(SHORT))
    assert caveats[0] == Caveat(
        code="alert_policy",
        text=(
            "Outbreaks were defined with a percentile threshold based on 2 of the 5 requested years "
            "of past data, so the outbreak threshold may be less reliable."
        ),
    )
    assert [c.code for c in caveats] == ["alert_policy", "backtest_only"]


def test_the_policy_sentence_when_all_requested_years_were_used():
    caveats = build_caveats([], "decision_maker", facts=policy_facts(FULL))
    assert caveats == [Caveat(
        code="alert_policy",
        text="Outbreaks were defined with a percentile threshold based on 5 years of past data.",
    )]


def test_the_policy_sentence_replaces_short_baseline_for_the_decision_maker():
    """Both would say the same thing: the policy sentence gives the years and the warning."""
    caveats = build_caveats(["backtest_only", "short_baseline"], "decision_maker", facts=policy_facts(SHORT))
    assert [c.code for c in caveats] == ["alert_policy", "backtest_only"]


def test_short_baseline_stays_for_the_decision_maker_without_an_alert_policy():
    caveats = build_caveats(["short_baseline"], "decision_maker", facts={})
    assert [c.code for c in caveats] == ["short_baseline"]


def test_one_year_is_singular():
    one = {"strategy": "percentile", "baseline_years_requested": 1, "baseline_years_used": 1}
    assert build_caveats([], "decision_maker", facts=policy_facts(one))[0].text == (
        "Outbreaks were defined with a percentile threshold based on 1 year of past data."
    )


def test_the_policy_code_has_no_entry_in_the_fixed_sentences():
    """alert_policy is computed from the facts, so it is not in CAVEAT_TEXTS."""
    assert ALERT_POLICY_CODE == "alert_policy" and ALERT_POLICY_CODE not in CAVEAT_TEXTS


def test_no_policy_sentence_without_an_alert_policy():
    assert build_caveats([], "decision_maker", facts={}) == []


@pytest.mark.parametrize("audience", [a for a in AUDIENCES if a not in POLICY_STATED_BY_CODE])
def test_other_audiences_state_the_policy_themselves(audience):
    assert build_caveats([], audience, facts=policy_facts(SHORT)) == []
