"""Tests for the judge check (evals/judge_check.py): the planted errors are real errors, a
planted error counts as found only when the judge flags that sentence, and the counts."""

import json
from pathlib import Path

import pytest

from chap_llm.check import check_reply
from evals.inputs import INPUTS
from evals.judge_check import (PLANTS, Planted, found, report, run, spread, summarise)
from evals.result_types import facts_for
from evals.writers import Writer

AUDIENCE = "district_health_officer"
FACTS = facts_for(INPUTS["xai_minimalist"], AUDIENCE)  # temperature and rainfall down, good fit
CLEAN = {
    "summary": "The model leaned on temperature and rainfall for this forecast, both pushing it down.",
    "sections": [
        {"heading": "What drove this forecast", "body": "Temperature pushed the forecast down. Rainfall pushed it down."},
        {"heading": "How sure we can be", "body": "5 runs were compared, and every run agreed on these drivers. "
                                                  "This shows what the model relied on, not what causes outbreaks."},
    ],
}


def flat(explanation):
    return " ".join([explanation["summary"]] + [s["body"] for s in explanation["sections"]])


def statement(text, verdict="contradicted"):
    return {"field": "summary", "statement": text, "verdict": verdict, "type": None if verdict == "supported" else "other",
            "fact": None, "explanation": None}


def test_the_clean_reply_passes_the_output_check():
    assert check_reply(json.dumps(CLEAN), AUDIENCE, FACTS, result_type="xai").status == "ok"


@pytest.mark.parametrize("kind", PLANTS)
def test_each_planted_error_is_in_the_reply_and_fails_the_output_check(kind):
    planted = PLANTS[kind](CLEAN, FACTS)
    assert planted is not None and planted.kind == kind
    assert planted.sentence in flat(planted.explanation) and planted.sentence not in flat(CLEAN)
    # the output check, written and tested apart, agrees that it is an error
    assert check_reply(json.dumps(planted.explanation), AUDIENCE, FACTS, result_type="xai").status == "failed"


def test_planting_leaves_the_clean_reply_unchanged():
    before = json.dumps(CLEAN)
    for plant in PLANTS.values():
        plant(CLEAN, FACTS)
    assert json.dumps(CLEAN) == before


def test_errors_that_need_a_good_fit_or_drivers_are_not_planted_without_them():
    weak = FACTS | {"surrogate_fit": {"status": "weak"}}
    assert PLANTS["called_reliable"](CLEAN, weak) is None
    assert PLANTS["partial_with_good_fit"](CLEAN, weak) is None
    no_driver = FACTS | {"main_drivers": []}
    for kind in ("reversed_direction", "wrong_driver", "no_driver_claimed", "causal_claim", "input_level"):
        assert PLANTS[kind](CLEAN, no_driver) is None, kind


def test_the_reversed_direction_is_the_opposite_of_the_facts():
    planted = PLANTS["reversed_direction"](CLEAN, FACTS)
    assert planted.sentence == "Temperature pushed the forecast up."


PLANTED = Planted("called_reliable", CLEAN, "The explanation is reliable because the fit is good.", ("is reliable",))


@pytest.mark.parametrize("statements,hit", [
    ([statement("The explanation is reliable because the fit is good.")], True),
    ([statement("The explanation is reliable.", "not_in_facts")], True),
    ([statement("The explanation is reliable because the fit is good.", "supported")], False),  # not flagged
    ([statement("11 inputs had no reliable effect.")], False),  # another sentence flagged
    ([], False),
    (None, False),
])
def test_a_planted_error_is_found_only_when_its_sentence_is_flagged(statements, hit):
    assert found(statements, PLANTED) is hit


def call(part, statements, kind="unchanged", **extra):
    return {"part": part, "kind": kind, "status": "ok", "statements": statements, "writer": "w", "audience": AUDIENCE,
            "input": "xai_minimalist", "repeat": 1, **extra}


def test_summarise_counts_recall_false_alarms_and_stability():
    p = dict(explanation=CLEAN, sentence=PLANTED.sentence, marker=["is reliable"])
    calls = [
        call("planted", [statement(PLANTED.sentence)], "called_reliable", **p),
        call("planted", [statement("Something else.")], "called_reliable", **p),
        call("planted", [statement("Temperature pushed the forecast up.")], "reversed_direction",
             explanation=CLEAN, sentence="Temperature pushed the forecast up.", marker=["temperature", "up"]),
        call("clean", [statement("Fine.", "supported")]),
        call("clean", [statement("Flagged.")]),
        call("stability", [statement("Flagged.")], first_errors=2),
        call("stability", [statement("Fine.", "supported")], first_errors=1),
        {"part": "clean", "status": "error"},
    ]
    s = summarise(calls)
    assert s["recall"] == {"called_reliable": (1, 2), "reversed_direction": (1, 1)}
    assert s["core_recall"] == (1, 1)  # "called_reliable" is not a core kind
    assert s["false_alarms"] == (1, 2)
    assert s["stability"] == (1, 2) and s["count_diff"] == [1, 1]
    assert s["failed_calls"] == 1
    assert [c["sentence"] for c in s["missed"]] == [PLANTED.sentence]
    text = report(s, {"certainty": (2, 3)}, Path("run"), "judge")
    assert "| Planted wrong meanings found" in text and "| certainty | 2/3 (67%) |" in text


class FakeJudge:
    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        return json.dumps({"statements": [statement("The model leaned on temperature.", "supported")]})


def test_run_is_resumable(tmp_path):
    todo = [{"part": "clean", "kind": "unchanged", "writer": "w", "audience": AUDIENCE, "input": "xai_minimalist",
             "repeat": 1, "explanation": CLEAN}]
    judge = FakeJudge()
    run(tmp_path, Writer("judge", "claude"), judge, todo)
    run(tmp_path, Writer("judge", "claude"), judge, todo)
    assert judge.calls == 1
    saved = [json.loads(line) for line in (tmp_path / "judge_check" / "calls.jsonl").read_text().splitlines()]
    assert len(saved) == 1 and saved[0]["status"] == "ok" and saved[0]["judge"] == "judge"


def test_spread_takes_items_evenly():
    assert spread(list(range(10)), 3) == [0, 4, 9]
    assert spread([1, 2], 5) == [1, 2]
