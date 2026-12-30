"""Eval harness: one overview of every run so far, both layers (CLIM-2178).

    uv run python -m evals.overview

Writes evals/runs/OVERVIEW.md: one column per run folder (sorted by name, so by date),
the layer 1 pass rate and the layer 2 errors per reply per writer and audience. The
numbers are rebuilt from the data in each run folder (replies.jsonl, judgements.jsonl),
never read from old report files. Counts only, no reply text. It stays local (runs/ is
gitignored): numbers that back a decision go into FINDINGS.md.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals import header as h
from evals.inputs import RUNS
from evals.judge import counted_judgements, read_judgements, summarise_judgements
from evals.report import BY_AUDIENCE, BY_INPUT, LABELS, percent, newest_inputs, summarise
from evals.result_types import RESULT_TYPES, result_type_of
from evals.run import REPLIES, read_records

OVERVIEW = "OVERVIEW.md"

HOW_TO_READ = """\
## How to read this

- **One section per result type** (evaluation, xai, signal): their numbers are never mixed.
- **One column per run folder**, sorted by name (date first). A dash means the writer,
  audience or input was not in that run.
- **By input**: each input comes from a different forecast model or dataset, and the main
  tables pool all inputs of a run. When runs used other inputs, compare them on the
  by-input tables.
- **Layer 1** is the output check (code): pass rate is `ok` out of all calls except
  errors. A reply can pass and still be wrong in plain words.
- **Layer 2** is an LLM judge: errors per reply (contradicted or not-in-the-facts
  statements), with the counts behind it. Each distinct reply text is judged once. There
  is one table per judge and judge prompt version, so verdicts from different judges or
  prompts are never mixed in one number. The judge can be wrong: see each run's full
  layer 2 report before acting on a number.
- Each run's details (code commit, inputs, settings) are in its `reports/` folder.
"""


def build_overview(runs_dir: Path) -> str:
    runs = sorted(folder for folder in Path(runs_dir).iterdir() if (folder / REPLIES).exists())
    lines = [f"# Eval overview ({h.now().strftime('%Y-%m-%d %H:%M')})", "", "## Runs", "",
             "| Run | Replies written | Writers | Settings | Inputs |", "|---|---|---|---|---|"]
    # One table per result type and grouping: by audience, and by input (each forecast model
    # its own row, so runs on other inputs stay comparable input by input).
    layer1: dict[tuple[str, tuple[str, str]], dict[str, dict[tuple[str, str], str]]] = defaultdict(dict)
    layer2: dict[tuple[str, str, str, tuple[str, str]], dict[str, dict[tuple[str, str], str]]] = defaultdict(dict)
    for folder in runs:
        all_records = read_records(folder)
        records = newest_inputs(all_records)
        lines.append(f"| {folder.name} | {h.replies_written(folder)} | {h.cell(h.writers_line(records))} "
                     f"| {h.cell(h.run_settings(folder))} | {h.cell(h.inputs_line(records))} |")
        for kind in dict.fromkeys(result_type_of(r) for r in records):
            of_kind = [r for r in records if result_type_of(r) == kind]
            for by in (BY_AUDIENCE, BY_INPUT):
                layer1[(kind, by)][folder.name] = {
                    key: percent(row["pass_rate"]) for key, row in summarise(of_kind, by).items()}
        by_judge: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for j in read_judgements(folder):
            by_judge[(result_type_of(j), j["judge"], j.get("judge_prompt") or "unknown")].append(j)
        for judge_key, judgements in by_judge.items():
            judgements = counted_judgements(judgements, all_records)
            for by in (BY_AUDIENCE, BY_INPUT):
                layer2[(*judge_key, by)][folder.name] = {
                    key: (f"{row['errors'] / row['judged']:.1f} ({row['errors']} errors, {row['judged']} replies)"
                          if row["judged"] else "-")
                    for key, row in summarise_judgements(judgements, by)["rows"].items()
                }

    order = {kind: i for i, kind in enumerate(RESULT_TYPES)}
    for kind in sorted({kind for kind, _ in layer1}, key=lambda k: order.get(k, 99)):
        lines += ["", f"## {kind}", "",
                  f"### Layer 1: pass rate (output check), {kind}", "", *_table(layer1[(kind, BY_AUDIENCE)], BY_AUDIENCE)]
        lines += [f"### Layer 1: pass rate by input, {kind}", "", *_table(layer1[(kind, BY_INPUT)], BY_INPUT)]
        lines += [f"### Layer 2: errors per reply (LLM judge), {kind}", ""]
        judged = {key: columns for key, columns in layer2.items() if key[0] == kind}
        if not judged:
            lines += ["No judge runs yet.", ""]
        for (_, judge, prompt, by), columns in sorted(judged.items(), key=lambda item: (item[0][1], item[0][2], item[0][3] != BY_AUDIENCE)):
            title = f"#### judge {judge}, prompt {prompt}" + (", by input" if by == BY_INPUT else "")
            lines += [title, "", *_table(columns, by)]
    lines.append(HOW_TO_READ)
    return "\n".join(lines)


def _table(columns: dict[str, dict[tuple[str, str], str]], by: tuple[str, str]) -> list[str]:
    """Rows: writer and audience (or input), in first-seen order. Columns: run folders."""
    names = sorted(columns)
    rows = list(dict.fromkeys(key for name in names for key in columns[name]))
    lines = [f"| {LABELS[by[0]]} | {LABELS[by[1]]} | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for first, second in rows:
        cells = [columns[name].get((first, second), "-") for name in names]
        lines.append(f"| {first} | {second} | " + " | ".join(cells) + " |")
    return lines + [""]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=RUNS, help="the folder with the run folders")
    args = parser.parse_args(argv)
    text = build_overview(args.runs)
    (args.runs / OVERVIEW).write_text(text)
    print(text)
    print(f"Wrote {args.runs / OVERVIEW} (counts only; stays local).")


if __name__ == "__main__":
    main()
