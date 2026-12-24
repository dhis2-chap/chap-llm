"""Eval harness, layer 1: count the output check results per writer and audience.

    uv run python -m evals.report evals/runs/2026-12-12_naive_model

Writes reports/layer1_check.md and .json in the run folder (the latest only: rebuilt
from replies.jsonl at any time; the header says when). The report has
counts only, never reply text, so it can be shared. Wrong meaning in plain words is not
counted here: the output check cannot see it. That is layer 2, the LLM judge (judge.py).

It also writes reports/layer1_failed_replies.md: every distinct reply the check failed,
with its problems, to sort by hand into "check right" and "check wrong" (a correct reply
the check rejects is a false failure). It holds reply text, so it stays in runs/.
"""

from __future__ import annotations

import argparse
import sys
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from evals import header as h
from evals.result_types import result_type_of
from evals.run import REPLIES, read_records

STATUSES = ("ok", "failed", "cut_off", "empty", "error")


def newest_inputs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only the records for the newest version of each input file, per writer and audience.
    A regenerated input has a new hash, and its old replies would otherwise be counted as
    the same cases. A writer not rerun on the new version keeps its old rows."""
    def group(record):
        return record["writer"], record["audience"], record["input"]

    newest = {group(record): record["input_sha256"] for record in records}  # the last one wins
    return [record for record in records if record["input_sha256"] == newest[group(record)]]


def _without_retried_errors(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A failed call is tried again on resume: count only its later result."""
    def key(record):
        return record["input"], record["input_sha256"], record["audience"], record["writer"], record["repeat"]

    last = {key(record): index for index, record in enumerate(records)}
    return [record for index, record in enumerate(records)
            if record["status"] != "error" or last[key(record)] == index]


# How the rows are grouped. By audience is the main table. By input gives each forecast
# model its own row, so runs on other inputs can still be compared input by input.
BY_AUDIENCE = ("writer", "audience")
BY_INPUT = ("writer", "input")
LABELS = {"writer": "Writer", "audience": "Audience", "input": "Input"}


def summarise(records: list[dict[str, Any]], by: tuple[str, str] = BY_AUDIENCE) -> dict[tuple[str, str], dict[str, Any]]:
    """One row per value of ``by`` (writer and audience, or writer and input), in the order
    they first appear."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in _without_retried_errors(newest_inputs(records)):
        groups[(record[by[0]], record[by[1]])].append(record)

    rows = {}
    for key, group in groups.items():
        statuses = Counter(record["status"] for record in group)
        steps = Counter(step for record in group for step in record["failed_steps"])
        rows[key] = {
            "n": len(group),
            **{status: statuses[status] for status in STATUSES},
            # A server error or timeout says nothing about the model; an empty reply does.
            "pass_rate": _rate(statuses["ok"], len(group) - statuses["error"]),
            "failed_steps": dict(steps.most_common()),
            "distinct_replies_per_case": _distinct_replies_per_case(group),
            "median_s": _median_s([r["duration_ms"] for r in group if r["status"] != "error"]),
        }
    return rows


def _median_s(durations_ms: list[int]) -> float | None:
    """Calls that failed take about 0 s (refused) or the whole timeout: left out."""
    return round(median(durations_ms) / 1000, 1) if durations_ms else None


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def _distinct_replies_per_case(group: list[dict[str, Any]]) -> float | None:
    """How many different texts the repeats of one case gave, averaged over the cases.
    1.0 means the repeats were copies (temperature 0), so more repeats add nothing."""
    by_case: dict[tuple[str, str], set[str]] = defaultdict(set)  # a case is one input for one audience
    for record in group:
        if record["status"] in ("ok", "failed"):  # a cut-off fragment is not a reply
            by_case[(record["input"], record["audience"])].add(record["reply"])
    return round(mean(len(texts) for texts in by_case.values()), 2) if by_case else None


def to_markdown(rows: dict[tuple[str, str], dict[str, Any]], by: tuple[str, str] = BY_AUDIENCE) -> str:
    lines = [
        f"| {LABELS[by[0]]} | {LABELS[by[1]]} | Calls | Pass rate | ok | Failed | Cut off | Empty | Errors | Failed steps "
        "| Distinct replies per case | Median time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (first, second), row in rows.items():
        steps = ", ".join(f"{step} {count}" for step, count in row["failed_steps"].items()) or "-"
        lines.append(
            f"| {first} | {second} | {row['n']} | {percent(row['pass_rate'])} | {row['ok']} | {row['failed']} "
            f"| {row['cut_off']} | {row['empty']} | {row['error']} | {steps} | {row['distinct_replies_per_case']} | {_dash(row['median_s'])} |"
        )
    return "\n".join(lines) + "\n"


HOW_TO_READ = """\
## How to read this

Layer 1 is the output check, plain code run on every reply. It checks the JSON shape and
headings (parse), every number, count and status word against the facts, location names,
and the policy sentence. It gives the same answer every time, but it cannot see meaning:
a reply can pass here and still be wrong in plain words. That is layer 2, the LLM judge.

- **Pass rate**: `ok` out of all calls except `error` (server down, timeout), which says
  nothing about the model. Cut-off and empty replies count as not passed.
- **Statuses**: `ok` passed; `failed` the check found problems (Failed steps says where);
  `cut_off` stopped at max_tokens; `empty` the model returned no text; `error` the call failed.
- **Distinct replies per case**: different texts among the repeats of one input for one audience. 1.0 means
  the repeats were copies, so more repeats add nothing.
- **Median time**: the model call only, errors left out.
- **By input**: the same counts per writer and input. Each input comes from a different
  forecast model or dataset, so compare runs with other inputs on this table.
"""


def render(rows: dict[tuple[str, str], dict[str, Any]], meta: dict[str, Any],
           by_input: dict[tuple[str, str], dict[str, Any]] | None = None) -> str:
    lines = h.header(f"Layer 1 report (output check): {meta['run']}", [
        ("Date", meta["date"]),
        ("Result type", meta.get("result_type", "evaluation")),
        ("Code", meta["code"]),
        ("Run", f"{meta['run']}, replies written up to {meta['replies_written']}"),
        ("Writers", meta["writers"]),
        ("Settings", meta["settings"]),
        ("Inputs", meta["inputs"]),
        ("Calls", f"{meta['calls']}" + (f" ({meta['left_out']} to an older input version left out)"
                                        if meta["left_out"] else "")),
    ])
    text = "\n".join(lines) + "\n## Results\n\n" + to_markdown(rows) + "\n"
    if by_input:
        text += "## By input\n\n" + to_markdown(by_input, BY_INPUT) + "\n"
    return text + HOW_TO_READ


def failed_replies(records: list[dict[str, Any]]) -> str:
    """Every distinct failed reply (newest input versions), with its failed steps, problems
    and text, and two boxes to tick: was the check right or wrong?"""
    seen: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in _without_retried_errors(newest_inputs(records)):
        if record["status"] == "failed":
            seen[(record["writer"], record["audience"], record["input"], record["reply"])].append(record)
    lines = [f"# Failed replies ({len(seen)} distinct)", "",
             "Holds reply text: keep it in runs/. For each reply, tick one box: the check was right "
             "(the reply is wrong) or wrong (the reply is correct, a false failure).", ""]
    for number, ((writer, audience, name, reply), group) in enumerate(seen.items(), start=1):
        first = group[0]
        repeats = ", ".join(f"#{r['repeat']}" for r in group)
        lines += [f"## {number}. {writer} / {audience} / {name} ({result_type_of(first)}), repeats {repeats}", "",
                  f"Failed steps: {', '.join(first.get('failed_steps', []))}", "",
                  *[f"- {problem}" for problem in first.get("problems", [])], "",
                  "```", reply or "", "```", "",
                  "- [ ] check right", "- [ ] check wrong (false failure), step: ", ""]
    return "\n".join(lines)


def _dash(value: float | None) -> str:
    return "-" if value is None else str(value)


def percent(rate: float | None) -> str:
    return "-" if rate is None else f"{rate:.0%}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    if not (args.run_dir / REPLIES).exists():
        sys.exit(f"STOPPED: no {REPLIES} in {args.run_dir}. Check the run folder name.")

    records = read_records(args.run_dir)
    current = newest_inputs(records)
    rows = summarise(records)
    moment = h.now()
    meta = {
        "run": args.run_dir.resolve().name,
        "date": moment.strftime("%Y-%m-%d %H:%M"),
        "result_type": ", ".join(dict.fromkeys(result_type_of(r) for r in current)) or "-",
        "code": h.code_version(),
        "replies_written": h.replies_written(args.run_dir),
        "writers": h.writers_line(current),
        "settings": h.run_settings(args.run_dir),
        "inputs": h.inputs_line(current),
        "calls": sum(row["n"] for row in rows.values()),
        "left_out": len(records) - len(current),
    }
    by_input = summarise(records, BY_INPUT)
    text = render(rows, meta, by_input)
    stem = h.reports_dir(args.run_dir) / "layer1_check"
    stem.with_suffix(".md").write_text(text)
    stem.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": [
        {"writer": writer, "audience": audience, **row} for (writer, audience), row in rows.items()
    ], "rows_by_input": [
        {"writer": writer, "input": name, **row} for (writer, name), row in by_input.items()
    ]}, indent=2))
    failed = h.reports_dir(args.run_dir) / "layer1_failed_replies.md"
    failed.write_text(failed_replies(records))
    print(text)
    print(f"Wrote {stem}.md and .json (counts only: safe to share), and {failed.name} (holds reply text: "
          "keep it in runs/).")


if __name__ == "__main__":
    main()
