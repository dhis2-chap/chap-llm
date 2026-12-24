"""Tests for the layer 1 report (evals/report.py): counts per writer and audience."""

import pytest

from evals.report import main, summarise, to_markdown, failed_replies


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
    assert sorted(p.name for p in (tmp_path / "reports").iterdir()) == [
        "layer1_check.json", "layer1_check.md", "layer1_failed_replies.md"]


def test_rows_can_be_grouped_by_writer_and_input():
    """With several forecast models as inputs, each input needs its own row: a pooled pass
    rate cannot be compared with a run on other inputs."""
    rows = summarise([record(input="a"), record(input="a", audience="decision_maker"),
                      record(input="b", status="failed", failed_steps=["numbers"])], by=("writer", "input"))
    assert {key: row["pass_rate"] for key, row in rows.items()} == {("a", "a"): 1.0, ("a", "b"): 0.0}
    text = to_markdown(rows, by=("writer", "input"))
    assert "| Writer | Input |" in text and "| a | b |" in text


def test_the_report_has_a_table_by_input(tmp_path):
    import json

    records = [record(input="laos_small"), record(input="lao_large", status="failed", failed_steps=["numbers"])]
    (tmp_path / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "settings.json").write_text(json.dumps({"temperature": 0.0, "constrained_json": False}))
    main([str(tmp_path)])
    text = (tmp_path / "reports" / "layer1_check.md").read_text()
    by_input = text.split("## By input")[1]
    assert "| a | laos_small | 1 | 100% |" in by_input and "| a | lao_large | 1 | 0% |" in by_input


def test_distinct_replies_count_each_input_and_audience_as_its_own_case():
    """Grouped by input, the audiences differ: their replies are not repeats of one case."""
    records = [record(audience=audience, repeat=repeat, reply=f"text for {audience}")
               for audience in ("epidemiologist", "decision_maker") for repeat in (1, 2)]
    rows = summarise(records, by=("writer", "input"))
    assert rows[("a", "small")]["distinct_replies_per_case"] == 1.0


# ── the failed replies, to sort by hand ───────────────────────────────────────

def test_each_distinct_failed_reply_is_listed_once_with_its_problems_and_text():
    failed = dict(status="failed", failed_steps=["causal"], reply="SECRET REPLY")
    text = failed_replies([
        record(repeat=1, **failed) | {"problems": ["causal: a claim that an input causes outbreaks."]},
        record(repeat=2, **failed) | {"problems": ["causal: a claim that an input causes outbreaks."]},
        record(repeat=3),
    ])
    assert "# Failed replies (1 distinct)" in text
    assert "repeats #1, #2" in text and "Failed steps: causal" in text
    assert "- causal: a claim that an input causes outbreaks." in text and "SECRET REPLY" in text
    assert "- [ ] check right" in text and "- [ ] check wrong (false failure)" in text


def test_the_report_names_the_result_type(tmp_path):
    import json

    (tmp_path / "replies.jsonl").write_text(json.dumps(record(input="xai_minimalist") | {"result_type": "xai"}) + "\n")
    main([str(tmp_path)])
    assert "| Result type | xai |" in (tmp_path / "reports" / "layer1_check.md").read_text()
