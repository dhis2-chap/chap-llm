"""Eval harness, layer 1: count the output check results per writer and audience.

    uv run python -m evals.report evals/runs/first

Writes report.md and report.json next to replies.jsonl. The report has counts only,
never reply text, so it can be shared. Wrong meaning in plain words is not counted here:
the output check cannot see it. That is layer 2, the LLM judge (a later step).
"""

from __future__ import annotations

import argparse
import sys
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from evals.run import REPLIES, read_records

STATUSES = ("ok", "failed", "cut_off", "empty", "error")


def newest_inputs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only the records for the newest version of each input file. A regenerated input has
    a new hash, and its old replies would otherwise be counted as the same cases."""
    newest = {record["input"]: record["input_sha256"] for record in records}  # the last one wins
    return [record for record in records if record["input_sha256"] == newest[record["input"]]]


def summarise(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """One row per (writer, audience), in the order they first appear."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in newest_inputs(records):
        groups[(record["writer"], record["audience"])].append(record)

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
            "median_s": round(median(record["duration_ms"] for record in group) / 1000, 1),
        }
    return rows


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def _distinct_replies_per_case(group: list[dict[str, Any]]) -> float | None:
    """How many different texts the repeats of one case gave, averaged over the cases.
    1.0 means the repeats were copies (temperature 0), so more repeats add nothing."""
    by_case: dict[str, set[str]] = defaultdict(set)
    for record in group:
        if record["status"] in ("ok", "failed"):  # a cut-off fragment is not a reply
            by_case[record["input"]].add(record["reply"])
    return round(mean(len(texts) for texts in by_case.values()), 2) if by_case else None


def to_markdown(rows: dict[tuple[str, str], dict[str, Any]]) -> str:
    lines = [
        "| Writer | Audience | Calls | Pass rate | ok | Failed | Cut off | Empty | Errors | Failed steps "
        "| Distinct replies per case | Median time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (writer, audience), row in rows.items():
        steps = ", ".join(f"{step} {count}" for step, count in row["failed_steps"].items()) or "-"
        lines.append(
            f"| {writer} | {audience} | {row['n']} | {_percent(row['pass_rate'])} | {row['ok']} | {row['failed']} "
            f"| {row['cut_off']} | {row['empty']} | {row['error']} | {steps} | {row['distinct_replies_per_case']} | {row['median_s']} |"
        )
    lines.append("")
    lines.append("Pass rate: ok out of all calls except errors (server down, timeout). "
                 "Cut-off and empty replies count as not passed.")
    return "\n".join(lines) + "\n"


def _percent(rate: float | None) -> str:
    return "-" if rate is None else f"{rate:.0%}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    if not (args.run_dir / REPLIES).exists():
        sys.exit(f"STOPPED: no {REPLIES} in {args.run_dir}. Check the run folder name.")

    records = read_records(args.run_dir)
    if left_out := len(records) - len(newest_inputs(records)):
        print(f"Note: {left_out} replies to an older version of an input file are left out.")
    rows = summarise(records)
    text = to_markdown(rows)
    (args.run_dir / "report.md").write_text(text)
    (args.run_dir / "report.json").write_text(json.dumps(
        [{"writer": writer, "audience": audience, **row} for (writer, audience), row in rows.items()], indent=2
    ))
    print(text)


if __name__ == "__main__":
    main()
