"""The caveat sentences: written by code, one per caveat code and audience.

The LLM does not write caveats. The facts layer lists the codes that apply, and
build_caveats turns them into fixed sentences for the audience.
"""

import re

import pytest

from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.caveats import CAVEAT_TEXTS, Caveat, build_caveats
from tests.factories import make_result

# One scenario per code that the facts layer can emit (see the same list in tests/prompt).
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


def test_every_code_the_facts_layer_can_emit_has_a_sentence_for_every_audience():
    codes = emitted_codes()
    assert len(codes) >= 11, codes
    for code in codes:
        assert set(CAVEAT_TEXTS[code]) == set(AUDIENCES), code


def test_there_is_no_sentence_for_a_code_that_is_never_emitted():
    assert set(CAVEAT_TEXTS) == emitted_codes()


@pytest.mark.parametrize("audience", AUDIENCES)
def test_sentences_are_plain_text_without_digits_or_code_words(audience):
    for code, by_audience in CAVEAT_TEXTS.items():
        text = by_audience[audience]
        assert text.strip() == text and text.endswith("."), (code, audience)
        assert not re.search(r"\d|_", text), (code, audience)


def test_a_sentence_differs_between_audiences_for_at_least_one_code():
    """The point of choosing the sentence by audience: not every audience gets the same text."""
    assert any(len(set(by_audience.values())) > 1 for by_audience in CAVEAT_TEXTS.values())


@pytest.mark.parametrize("audience", AUDIENCES)
def test_build_caveats_returns_code_and_text_in_the_order_of_the_codes(audience):
    caveats = build_caveats(["short_baseline", "backtest_only"], audience)
    assert caveats == [
        Caveat(code="short_baseline", text=CAVEAT_TEXTS["short_baseline"][audience]),
        Caveat(code="backtest_only", text=CAVEAT_TEXTS["backtest_only"][audience]),
    ]


def test_the_same_code_and_audience_always_give_the_same_text():
    assert build_caveats(["few_splits"], "epidemiologist") == build_caveats(["few_splits"], "epidemiologist")


def test_no_codes_gives_an_empty_list():
    assert build_caveats([], "decision_maker") == []


def test_an_unknown_code_raises():
    with pytest.raises(ValueError, match="no_such_code"):
        build_caveats(["no_such_code"], "epidemiologist")


def test_an_unknown_audience_raises():
    with pytest.raises(ValueError):
        build_caveats(["backtest_only"], "journalist")


def test_a_caveat_has_only_code_and_text():
    assert set(Caveat(code="a", text="b").model_dump()) == {"code", "text"}
