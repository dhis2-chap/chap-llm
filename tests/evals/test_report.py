"""Tests for the layer 1 report (evals/report.py): counts per writer and audience."""

import pytest

from evals.report import main, summarise, to_markdown


def record(writer="a", audience="epidemiologist", status="ok", failed_steps=(), reply="R", repeat=1,
           input="small", duration_ms=1000):
    return {
        "input": input, "audience": audience, "writer": writer, "repeat": repeat, "status": status,
        "failed_steps": list(failed_steps), "reply": reply, "duration_ms": duration_ms,
        "input_sha256": "hash-" + input,
    }


def test_statuses_are_counted_per_writer_and_audience():
    rows = summarise([
        record(status="ok"), record(status="failed", failed_steps=["numbers"]), record(status="cut_off"),
        record(status="error", reply=None), record(writer="b"),
    ])
    a = rows[("a", "epidemiologist")]
    assert (a["n"], a["ok"], a["failed"], a["cut_off"], a["error"]) == (4, 1, 1, 1, 1)
    assert rows[("b", "epidemiologist")]["n"] == 1


def test_the_pass_rate_leaves_out_calls_that_failed_but_counts_empty_replies():
    """A server error says nothing about the model; an empty reply does."""
    rows = summarise([record(status="ok"), record(status="cut_off"), record(status="empty", reply=None),
                      record(status="error", reply=None), record(status="error", reply=None)])
    row = rows[("a", "epidemiologist")]
    assert row["pass_rate"] == round(1 / 3, 3)
    assert row["empty"] == 1


def test_failed_steps_are_counted():
    rows = summarise([
        record(status="failed", failed_steps=["numbers", "names"]),
        record(status="failed", failed_steps=["numbers"]),
    ])
    assert rows[("a", "epidemiologist")]["failed_steps"] == {"numbers": 2, "names": 1}


def test_distinct_replies_are_counted_per_case_and_averaged():
    """Two cases: one gave the same reply three times, the other two different replies."""
    rows = summarise([
        record(input="small", reply="X", repeat=1), record(input="small", reply="X", repeat=2),
        record(input="small", reply="X", repeat=3),
        record(input="large", reply="Y", repeat=1), record(input="large", reply="Z", repeat=2),
    ])
    assert rows[("a", "epidemiologist")]["distinct_replies_per_case"] == 1.5


def test_cut_off_replies_are_not_counted_as_distinct_replies():
    rows = summarise([
        record(reply="X", repeat=1), record(reply="X", repeat=2),
        record(status="cut_off", reply="X-half", repeat=3), record(status="cut_off", reply=None, repeat=4),
    ])
    assert rows[("a", "epidemiologist")]["distinct_replies_per_case"] == 1


def test_only_the_newest_version_of_an_input_is_counted():
    """An input file regenerated between runs gets a new hash; old replies are left out."""
    rows = summarise([
        record(reply="old", repeat=1) | {"input_sha256": "old-hash"},
        record(reply="new", repeat=1) | {"input_sha256": "new-hash"},
        record(reply="new", repeat=2) | {"input_sha256": "new-hash"},
    ])
    assert rows[("a", "epidemiologist")]["n"] == 2
    assert rows[("a", "epidemiologist")]["distinct_replies_per_case"] == 1


def test_writers_not_rerun_on_a_new_input_version_keep_their_rows():
    """Writer a ran on the old file, writer b on the new one: both stay in the report."""
    rows = summarise([
        record(writer="a") | {"input_sha256": "old-hash"},
        record(writer="b") | {"input_sha256": "new-hash"},
    ])
    assert set(rows) == {("a", "epidemiologist"), ("b", "epidemiologist")}


def test_a_case_that_was_retried_is_counted_once_with_its_last_result():
    rows = summarise([record(status="error", reply=None), record(status="ok")])
    row = rows[("a", "epidemiologist")]
    assert (row["n"], row["ok"], row["error"]) == (1, 1, 0)


def test_the_median_time_leaves_out_errors():
    rows = summarise([record(duration_ms=20000, repeat=1), record(status="error", reply=None, duration_ms=1, repeat=2),
                      record(status="error", reply=None, duration_ms=1, repeat=3)])
    assert rows[("a", "epidemiologist")]["median_s"] == 20.0
    only_errors = summarise([record(status="error", reply=None)])
    assert only_errors[("a", "epidemiologist")]["median_s"] is None


def test_the_median_time_is_reported_in_seconds():
    rows = summarise([record(duration_ms=1000), record(duration_ms=3000), record(duration_ms=20000)])
    assert rows[("a", "epidemiologist")]["median_s"] == 3.0


def test_a_run_folder_without_replies_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="no replies.jsonl"):
        main([str(tmp_path / "frist")])


def test_the_markdown_has_one_row_per_writer_and_audience_and_no_reply_text():
    rows = summarise([
        record(writer="a", reply="SECRET-REPLY-TEXT"),
        record(writer="b", audience="decision_maker", status="failed", failed_steps=["names"]),
    ])
    text = to_markdown(rows)
    assert "| a | epidemiologist |" in text and "| b | decision_maker |" in text
    assert "names 1" in text
    assert "SECRET-REPLY-TEXT" not in text


# ── the dated report files ────────────────────────────────────────────────────

def test_main_writes_the_layer1_check_report_in_reports_with_a_header(tmp_path):
    import json

    records = [record(input="laos_small", writer="qwen2.5:3b"), record(input="laos_small", writer="phi4-mini")]
    (tmp_path / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "settings.json").write_text(json.dumps({"temperature": 0.0, "constrained_json": False}))
    main([str(tmp_path)])

    md, js = tmp_path / "reports" / "layer1_check.md", tmp_path / "reports" / "layer1_check.json"
    text = md.read_text()
    assert text.startswith(f"# Layer 1 report (output check): {tmp_path.name}")
    for label in ("| Date |", "| Code |", "| Writers |", "| Settings |", "| Inputs |", "| Calls |",
                  "## How to read this", "## Results"):
        assert label in text
    assert "qwen2.5:3b, phi4-mini" in text and "temperature 0.0" in text and "laos_small (sha hash-lao)" in text
    data = json.loads(js.read_text())
    assert data["meta"]["run"] == tmp_path.name and len(data["rows"]) == 2
    assert not (tmp_path / "report.md").exists()


def test_how_to_read_comes_after_the_results(tmp_path):
    import json

    (tmp_path / "replies.jsonl").write_text(json.dumps(record(input="laos_small")) + "\n")
    main([str(tmp_path)])
    text = (tmp_path / "reports" / "layer1_check.md").read_text()
    assert text.index("## Results") < text.index("## How to read this")


def test_a_new_report_replaces_the_last_one(tmp_path):
    import json

    (tmp_path / "replies.jsonl").write_text(json.dumps(record(input="laos_small")) + "\n")
    main([str(tmp_path)])
    main([str(tmp_path)])
    assert sorted(p.name for p in (tmp_path / "reports").iterdir()) == ["layer1_check.json", "layer1_check.md"]
