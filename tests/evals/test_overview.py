"""Tests for the overview across runs (evals/overview.py)."""

import json

from evals.overview import build_overview


def reply(writer="qwen2.5:3b", audience="epidemiologist", status="ok", repeat=1, text="SECRET REPLY"):
    return {"input": "laos_small", "input_sha256": "abcdef1234", "audience": audience, "writer": writer,
            "backend": "ollama", "repeat": repeat, "status": status, "failed_steps": [], "reply": text,
            "duration_ms": 1000}


def judgement(judge="claude-sonnet-5-5", prompt="e10fd986", verdicts=("contradicted", "supported"), repeat=1):
    return {"input": "laos_small", "input_sha256": "abcdef1234", "audience": "epidemiologist",
            "writer": "qwen2.5:3b", "repeat": repeat, "judge": judge, "judge_backend": "claude",
            "judge_prompt": prompt, "status": "ok", "statements": [
                {"field": "summary", "statement": "SECRET STATEMENT", "verdict": v,
                 "type": None if v == "supported" else "status", "fact": None, "explanation": "SECRET"}
                for v in verdicts]}


def make_run(runs, name, replies, judgements=(), settings=None):
    folder = runs / name
    folder.mkdir()
    (folder / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replies))
    (folder / "settings.json").write_text(json.dumps(settings or {"temperature": 0.0, "constrained_json": False}))
    if judgements:
        (folder / "judgements.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judgements))
    return folder


def test_each_run_is_a_column_in_date_order(tmp_path):
    make_run(tmp_path, "2026-12-20_schema_on", [reply(status="failed")], settings={"temperature": 0.0,
                                                                                   "constrained_json": True})
    make_run(tmp_path, "2026-12-12_naive_model", [reply()])
    text = build_overview(tmp_path)
    assert "| Writer | Audience | 2026-12-12_naive_model | 2026-12-20_schema_on |" in text
    assert "| qwen2.5:3b | epidemiologist | 100% | 0% |" in text
    assert "schema on" in text and "schema off" in text


def test_a_run_shows_its_writer_prompt_version_when_it_recorded_one(tmp_path):
    make_run(tmp_path, "2026-12-12_naive_model", [reply()])
    make_run(tmp_path, "2026-12-26_prompt_v2", [reply()], settings={"temperature": 0.0, "constrained_json": False,
                                                                     "writer_prompt": "a1b2c3d4"})
    text = build_overview(tmp_path)
    assert "reply schema off, writer prompt a1b2c3d4" in text
    assert text.count("writer prompt") == 1  # the older run recorded none


def test_layer2_has_one_table_per_judge_and_prompt_version(tmp_path):
    make_run(tmp_path, "2026-12-12_naive_model", [reply()], [
        judgement(), judgement(prompt="0ldv3rsn", verdicts=("contradicted", "contradicted")),
        judgement(judge="phi4-mini", verdicts=("supported",)),
    ])
    text = build_overview(tmp_path)
    assert "judge claude-sonnet-5-5, prompt e10fd986" in text
    assert "judge claude-sonnet-5-5, prompt 0ldv3rsn" in text
    assert "judge phi4-mini, prompt e10fd986" in text
    assert "| qwen2.5:3b | epidemiologist | 1.0 (1 errors, 1 replies) |" in text
    assert "| qwen2.5:3b | epidemiologist | 2.0 (2 errors, 1 replies) |" in text


def test_a_run_missing_a_writer_shows_a_dash(tmp_path):
    make_run(tmp_path, "2026-12-12_naive_model", [reply()])
    make_run(tmp_path, "2026-12-20_medium", [reply(writer="qwen2.5:14b")])
    text = build_overview(tmp_path)
    assert "| qwen2.5:14b | epidemiologist | - | 100% |" in text


def test_folders_without_replies_are_skipped_and_no_reply_text_is_shown(tmp_path):
    (tmp_path / "empty_folder").mkdir()
    make_run(tmp_path, "2026-12-12_naive_model", [reply()], [judgement()])
    text = build_overview(tmp_path)
    assert "empty_folder" not in text
    assert "SECRET" not in text
    assert text.index("## Layer 1") < text.index("## Layer 2") < text.index("## How to read this")


def test_a_judge_call_retried_after_an_error_is_counted_once(tmp_path):
    failed = judgement() | {"status": "error", "statements": None}
    make_run(tmp_path, "2026-12-12_naive_model", [reply()], [failed, judgement()])
    assert "| qwen2.5:3b | epidemiologist | 1.0 (1 errors, 1 replies) |" in build_overview(tmp_path)


def test_runs_with_other_inputs_are_compared_per_input(tmp_path):
    """A run with more inputs pools other forecast models into its writer rows; the by-input
    table keeps the shared input comparable."""
    make_run(tmp_path, "2026-12-12_naive_model", [reply()])
    make_run(tmp_path, "2026-12-20_four_models", [reply(), {**reply(status="failed"), "input": "lao_simple_multistep"}])
    text = build_overview(tmp_path)
    by_input = text.split("## Layer 1: pass rate by input")[1].split("##")[0]
    assert "| qwen2.5:3b | laos_small | 100% | 100% |" in by_input
    assert "| qwen2.5:3b | lao_simple_multistep | - | 0% |" in by_input


def test_layer2_also_has_a_table_by_input(tmp_path):
    make_run(tmp_path, "2026-12-12_naive_model", [reply()], [judgement()])
    text = build_overview(tmp_path)
    assert "| Writer | Input | 2026-12-12_naive_model |" in text
    assert "| qwen2.5:3b | laos_small | 1.0 (1 errors, 1 replies) |" in text


def test_each_result_type_has_its_own_section(tmp_path):
    make_run(tmp_path, "2026-12-12_naive_model", [reply()])
    make_run(tmp_path, "2026-12-27_xai_first", [reply(status="failed") | {"result_type": "xai"}],
             [judgement() | {"result_type": "xai"}],
             settings={"result_type": "xai", "temperature": 0.0, "constrained_json": False})
    text = build_overview(tmp_path)
    evaluation, xai = text.index("## evaluation"), text.index("## xai")
    assert evaluation < xai
    assert "| qwen2.5:3b | epidemiologist | 100% |" in text[evaluation:xai]
    assert "| qwen2.5:3b | epidemiologist | 0% |" in text[xai:]
    assert "2026-12-27_xai_first" not in text[evaluation:xai].split("### Layer 1")[1]
    assert "No judge runs yet." in text[evaluation:xai] and "#### judge claude-sonnet-5-5" in text[xai:]
