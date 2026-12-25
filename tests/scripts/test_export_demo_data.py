"""scripts/export_demo_data.py: which saved reply is shown, and its judge verdicts."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "scripts" / "export_demo_data.py"
spec = importlib.util.spec_from_file_location("export_demo_data", SCRIPT)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def record(repeat, status, writer="qwen2.5:14b"):
    return {"input": "lao_large", "audience": "epidemiologist", "writer": writer, "repeat": repeat, "status": status}


def test_the_first_reply_that_passed_is_shown():
    rows = [record(2, "ok"), record(1, "failed"), record(3, "ok")]
    assert export.pick_reply(rows, "lao_large", "epidemiologist", "qwen2.5:14b")["repeat"] == 2


def test_without_a_passing_reply_the_first_one_is_shown():
    rows = [record(2, "failed"), record(1, "failed")]
    assert export.pick_reply(rows, "lao_large", "epidemiologist", "qwen2.5:14b")["repeat"] == 1


def test_no_reply_for_the_case_gives_none():
    assert export.pick_reply([record(1, "ok", writer="qwen2.5:3b")], "lao_large", "epidemiologist", "qwen2.5:14b") is None


def test_the_judge_verdicts_belong_to_the_same_reply():
    statement = {"field": "summary", "statement": "Low error.", "verdict": "supported", "type": None, "fact": "accuracy.error_level", "explanation": None}
    judgements = [record(1, "ok") | {"statements": [statement | {"statement": "Other reply."}]}, record(2, "ok") | {"statements": [statement]}]
    assert export.judged(judgements, record(2, "ok")) == [statement]
    assert export.judged(judgements, record(3, "ok")) is None
