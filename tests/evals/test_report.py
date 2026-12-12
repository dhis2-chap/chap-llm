"""Tests for the layer 1 report (evals/report.py): counts per writer and audience."""

from evals.report import summarise, to_markdown


def record(writer="a", audience="epidemiologist", status="ok", failed_steps=(), reply="R", repeat=1,
           input="small", duration_ms=1000):
    return {
        "input": input, "audience": audience, "writer": writer, "repeat": repeat, "status": status,
        "failed_steps": list(failed_steps), "reply": reply, "duration_ms": duration_ms,
    }


def test_statuses_are_counted_per_writer_and_audience():
    rows = summarise([
        record(status="ok"), record(status="failed", failed_steps=["numbers"]), record(status="cut_off"),
        record(status="error", reply=None), record(writer="b"),
    ])
    a = rows[("a", "epidemiologist")]
    assert (a["n"], a["ok"], a["failed"], a["cut_off"], a["error"]) == (4, 1, 1, 1, 1)
    assert a["pass_rate"] == 0.25
    assert rows[("b", "epidemiologist")]["n"] == 1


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


def test_the_median_time_is_reported_in_seconds():
    rows = summarise([record(duration_ms=1000), record(duration_ms=3000), record(duration_ms=20000)])
    assert rows[("a", "epidemiologist")]["median_s"] == 3.0


def test_the_markdown_has_one_row_per_writer_and_audience_and_no_reply_text():
    rows = summarise([
        record(writer="a", reply="SECRET-REPLY-TEXT"),
        record(writer="b", audience="decision_maker", status="failed", failed_steps=["names"]),
    ])
    text = to_markdown(rows)
    assert "| a | epidemiologist |" in text and "| b | decision_maker |" in text
    assert "names 1" in text
    assert "SECRET-REPLY-TEXT" not in text
