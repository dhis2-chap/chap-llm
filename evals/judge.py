"""Eval harness, layer 2, discovery: an LLM judge reads each reply against its facts (CLIM-2178, CLIM-2376).

    uv run python -m evals.judge evals/runs/layer1 --judge anthropic:claude-sonnet-5-5 --sample 30

The judge splits a reply into statements, one claim each, and gives every statement a
verdict (supported, contradicted, not_in_facts) and, if it is not supported, a type. The
type list is open: "other" plus a description, so we can find kinds of error we have not
defined before we fix the list. Numbers are left to layer 1. Each result type has its own
judge prompt: its fact glossary, error types and prompt version (evals/result_types.py).

Rules: a model never judges its own replies; Claude judges only approved example inputs;
only replies that parsed are judged, each distinct text once. Writes
evals/runs/<name>/judgements.jsonl (resumable) and, per judge run,
reports/layer2_judge_<judge>.md (full, holds reply text: keep it in runs/), and
..._counts.md and .json (counts only: safe to share). Only the latest report is kept. --report-only rewrites the reports
without calling the judge. See evals/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import json
import logging
import sys
import time
import warnings
from collections import Counter, defaultdict
from functools import cache
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, ContextManager, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from chap_llm.check.parse import parse_reply
from chap_llm.facts.caveats import facts_for_llm
from chap_llm.llm.client import LLMClient, LLMError, OpenAICompatibleClient, ReplyCutOff
from evals import header as h
from evals.inputs import INPUTS
from evals.report import BY_AUDIENCE, BY_INPUT, LABELS, newest_inputs
from evals.result_types import RESULT_TYPES, Input, as_input, facts_for, result_type_of
from evals.run import end_with_newline, one_result_type, read_jsonl, read_records, require_approved_for_claude
from evals.writers import Writer, parse_writers, writer_config

JUDGEMENTS = "judgements.jsonl"
VERDICTS = ("supported", "contradicted", "not_in_facts")
MAX_TOKENS = 4000  # a reply has 15-30 statements, each with a short explanation


def judge_rules(result_type: str) -> str:
    """The rules for the judge. The error types and the example fact path depend on the
    result type; the rest is the same for all."""
    kind = RESULT_TYPES[result_type]
    return f"""\
Rules:
- Go through the summary and every section body. Split the text into statements, one claim each.
- Give each statement a verdict: "supported" (the facts say this), "contradicted" (the facts say
  something different), or "not_in_facts" (the facts say nothing about it, so it cannot be checked).
- Ignore numbers: another check has already verified every number. Judge what the words claim.
- Ignore style, tone and anything left out.
- For every statement that is not supported, give a type:
{kind.error_type_rules}\
- "field" is where the statement is: "summary" or "sections.<n>.body", counting from 0.
- "fact" is the path of the fact it concerns, such as "{kind.fact_example}", or null.
- For a supported statement, "type" and "explanation" are null. Otherwise "explanation" says
  briefly what the facts say instead.
"""


def judge_system(result_type: str, facts: dict[str, Any] | None = None) -> str:
    """The system prompt for these facts. Without facts: with every part of the glossary, for the prompt version."""
    kind = RESULT_TYPES[result_type]
    glossary = kind.case_glossary(facts) if facts and kind.case_glossary else kind.fact_glossary
    return f"""\
You check an explanation of {kind.subject} against the facts it was written from.
The facts were computed by code and are correct. Find every statement in the explanation that the
facts do not support.

{glossary}
{judge_rules(result_type)}
Return only JSON: {{"statements": [{{"field": ..., "statement": ..., "verdict": ..., "type": ...,
"fact": ..., "explanation": ...}}]}}
"""


MakeJudgeClient = Callable[[Writer], ContextManager[LLMClient]]


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    statement: str
    verdict: Literal[VERDICTS]
    type: str | None  # one of the result type's error types: checked in _one_judgement
    fact: str | None
    explanation: str | None


class JudgeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statements: list[Statement]


def judge_schema(result_type: str) -> dict[str, Any]:
    """The JSON schema sent as response_format (strict): every field required, nulls allowed."""
    nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    item = {
        "type": "object",
        "properties": {
            "field": {"type": "string"},
            "statement": {"type": "string"},
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "type": {"anyOf": [{"type": "string", "enum": list(RESULT_TYPES[result_type].error_types)},
                               {"type": "null"}]},
            "fact": nullable,
            "explanation": nullable,
        },
        "required": ["field", "statement", "verdict", "type", "fact", "explanation"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"statements": {"type": "array", "items": item}},
        "required": ["statements"],
        "additionalProperties": False,
    }


def judge_messages(facts: dict[str, Any], explanation: dict[str, Any],
                   result_type: str = "evaluation") -> tuple[str, str]:
    """The facts as the writer got them, and the reply (summary and sections; caveats are written by code)."""
    reply = {"summary": explanation.get("summary"), "sections": explanation.get("sections", [])}
    user = ("Facts:\n" + json.dumps(facts_for_llm(facts), indent=2, ensure_ascii=False)
            + "\n\nExplanation:\n" + json.dumps(reply, indent=2, ensure_ascii=False))
    return judge_system(result_type, facts), user


def prompt_version(system: str, user_example: str, schema: dict[str, Any]) -> str:
    """A short hash of what the judge is given: the system prompt, the format of the user
    message, and the schema. A judgement made with another version is judged again and
    left out of the report, so a report never mixes two prompts."""
    return hashlib.sha256((system + user_example + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[:8]


@cache
def judge_prompt_version(result_type: str) -> str:
    """The prompt version for a result type. Each result type has its own prompt, so its own version."""
    system, user = judge_messages({}, {"summary": "", "sections": []}, result_type)
    return prompt_version(system, user, judge_schema(result_type))


def judge(run_dir: Path, inputs: dict[str, Input | Path], judge_writer: Writer, make_client: MakeJudgeClient,
          sample: int | None = None) -> None:
    """Judge the replies not judged yet. ``inputs`` have one result type (a run folder
    holds one); a bare path is an evaluation file. ``make_client`` gives a client that
    sends ``judge_schema`` for that result type."""
    run_dir = Path(run_dir)
    inputs = {name: as_input(item) for name, item in inputs.items()}
    result_type = one_result_type(inputs)
    require_approved_for_claude(inputs, [judge_writer])
    path = run_dir / JUDGEMENTS
    done, dropped = read_jsonl(path)
    if dropped:
        path.write_text("".join(json.dumps(record) + "\n" for record in done))
    end_with_newline(path)
    # Only answers that fitted the schema are done: failed calls are tried again.
    done_keys = {_key(record) for record in current_judgements(done, judge_writer) if record["status"] == "ok"}

    todo = [r for r in _choose(read_records(run_dir), inputs, judge_writer, sample)
            if _key(r, judge_writer.name) not in done_keys]
    if not todo:
        return
    with make_client(judge_writer) as client:
        for record in todo:
            facts = facts_for(inputs[record["input"]], record["audience"])
            outcome = _one_judgement(client, facts, _explanation(record), result_type)
            with path.open("a") as f:
                f.write(json.dumps({
                    "result_type": result_type,
                    **{k: record[k] for k in ("input", "input_sha256", "audience", "writer", "repeat")},
                    "judge": judge_writer.name, "judge_backend": judge_writer.backend,
                    "judge_prompt": judge_prompt_version(result_type), **outcome,
                }) + "\n")
            print(f"{judge_writer.name} judged {record['writer']} {record['audience']} "
                  f"{record['input']} #{record['repeat']}: {outcome['status']}", flush=True)


def _choose(records: list[dict[str, Any]], inputs: dict[str, Input], judge_writer: Writer,
            sample: int | None, distinct: bool = True, warn: bool = True) -> list[dict[str, Any]]:
    """Replies that parsed, by other writers, to the current input files, each distinct
    text once. With a sample,
    take one from each (writer, audience, input) group in turn, so every group is covered."""
    hashes = {name: item.sha256() for name, item in inputs.items()}
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple] = set()
    older = 0
    for record in records:
        if record["status"] not in ("ok", "failed") or "parse" in record["failed_steps"]:
            continue
        if record["writer"] == judge_writer.name:
            continue
        if hashes.get(record["input"]) != record["input_sha256"]:
            older += 1
            continue
        text = _text(record)
        if distinct and text in seen:  # a repeat that copied an earlier text (temperature 0): judged once
            continue
        seen.add(text)
        groups[(record["writer"], record["audience"], record["input"])].append(record)
    if older and warn:
        warnings.warn(f"{older} replies to an older version of an input file (or an unknown input) are skipped.")
    in_turn = [r for row in zip_longest(*groups.values()) for r in row if r is not None]
    return in_turn if sample is None else in_turn[:sample]


def _text(record: dict[str, Any]) -> tuple:
    """A reply as the judge sees it: a fenced and a plain copy of one text are the same."""
    return (record["writer"], record["audience"], record["input"],
            json.dumps(_explanation(record), sort_keys=True))


def _explanation(record: dict[str, Any]) -> dict[str, Any]:
    """The reply as the output check read it (for example without a ```json fence)."""
    return parse_reply(record["reply"], record["audience"],
                       result_type=result_type_of(record)).explanation.model_dump()


def judge_explanation(client: LLMClient, facts: dict[str, Any], explanation: dict[str, Any],
                      result_type: str = "evaluation") -> dict[str, Any]:
    """One judge call on one reply: ``status`` and, when ok, the ``statements``. Also used by
    ``evals.judge_check``, which judges replies that are not in a run folder."""
    return _one_judgement(client, facts, explanation, result_type)


def _one_judgement(client: LLMClient, facts: dict[str, Any], explanation: dict[str, Any],
                   result_type: str = "evaluation") -> dict[str, Any]:
    system, user = judge_messages(facts, explanation, result_type)
    outcome: dict[str, Any] = {"statements": None, "error": None, "raw": None}
    started = time.perf_counter()
    try:
        answer = client.complete(system, user)
    except ReplyCutOff as exc:
        outcome |= {"status": "cut_off", "error": str(exc), "raw": exc.partial_reply}
    except LLMError as exc:
        outcome |= {"status": "error", "error": str(exc)}
    else:
        try:
            parsed = JudgeReply.model_validate_json(_without_fence(answer))
        except ValidationError as exc:
            outcome |= {"status": "invalid", "error": f"{exc.error_count()} schema errors", "raw": answer}
        else:
            allowed = RESULT_TYPES[result_type].error_types
            if wrong := sorted({s.type for s in parsed.statements if s.type is not None and s.type not in allowed}):
                outcome |= {"status": "invalid", "error": f"unknown type(s) {', '.join(wrong)}", "raw": answer}
            else:
                outcome |= {"status": "ok", "statements": [s.model_dump() for s in parsed.statements]}
    outcome["duration_ms"] = int((time.perf_counter() - started) * 1000)
    return outcome


_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.DOTALL)


def _without_fence(answer: str) -> str:
    """A judge may wrap its JSON in a ```json fence: read what is inside."""
    fenced = _FENCE.match(answer)
    return fenced.group(1) if fenced else answer


def _case(record: dict[str, Any]) -> tuple:
    """One reply: input version, audience, writer and repeat."""
    return record["input"], record["input_sha256"], record["audience"], record["writer"], record["repeat"]


def _key(record: dict[str, Any], judge_name: str | None = None) -> tuple:
    return (*_case(record), judge_name or record["judge"])


def read_judgements(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(Path(run_dir) / JUDGEMENTS)[0]


def current_judgements(judgements: list[dict[str, Any]], judge_writer: Writer) -> list[dict[str, Any]]:
    """This judge's judgements made with the current prompt version of their result type."""
    return [j for j in judgements if j["judge"] == judge_writer.name
            and j.get("judge_prompt") == judge_prompt_version(result_type_of(j))]


def counted_judgements(judgements: list[dict[str, Any]], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The judgements a report counts, for one judge and prompt version: only replies to the
    newest input version (as layer 1 counts them), and only the last judgement of a reply
    (a failed judge call is tried again)."""
    newest = {_case(record) for record in newest_inputs(records)}
    last = {_case(j): j for j in judgements if _case(j) in newest}
    return list(last.values())


# ── the discovery summary ─────────────────────────────────────────────────────

def summarise_judgements(judgements: list[dict[str, Any]], by: tuple[str, str] = BY_AUDIENCE) -> dict[str, Any]:
    """Per ``by`` (writer and audience, or writer and input): verdict counts, errors, and
    error types. An error is a
    contradicted or a not_in_facts statement: the discovery run showed not_in_facts holds
    wrong and made-up claims. Every "other" problem and every not_in_facts statement is
    listed, to read by hand."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for judgement in judgements:
        groups[(judgement[by[0]], judgement[by[1]])].append(judgement)
    rows, other, not_in_facts = {}, [], []
    for key, group in groups.items():
        judged = [j for j in group if j["status"] == "ok"]
        statements = [s for j in judged for s in j["statements"]]
        rows[key] = {
            "judged": len(judged),
            "invalid": len(group) - len(judged),
            "statements": len(statements),
            "verdicts": dict(Counter(s["verdict"] for s in statements)),
            "errors": len(errors := [s for s in statements if s["verdict"] != "supported"]),
            "error_types": dict(Counter(s["type"] or "untyped" for s in errors)),
        }
        other += [(*key, s["field"], s["explanation"] or s["statement"]) for s in statements if s["type"] == "other"]
        not_in_facts += [(*key, s["field"], s["statement"]) for s in statements if s["verdict"] == "not_in_facts"]
    return {"rows": rows, "other": other, "not_in_facts": not_in_facts}


HOW_TO_READ = """\
## How to read this

Layer 2 is an LLM judge. It reads each reply against the facts it was written from,
splits it into statements, one claim each, and gives each a verdict. Layer 1 (the output
check) has already checked every number, so the judge looks only at what the words claim.

- **Error**: a statement the facts contradict, or one they do not contain. A
  not-in-the-facts statement counts: in the first runs they were wrong or made-up claims.
- **Errors per reply**: errors divided by the replies judged. Each distinct reply text is
  judged once; repeats that copied an earlier text are not judged again. The table by input
  gives each forecast model its own row: compare runs with other inputs on that table.
- **Types**: {types}. The judge prompt says what each means. The types overlap: trust
  the error count more than the split by type.
- **The judge can be wrong**, and Claude as judge is not fully repeatable (it runs at its
  own temperature). Read the examples before acting on a number.
"""

def how_to_read(result_type: str) -> str:
    return HOW_TO_READ.format(types=", ".join(RESULT_TYPES[result_type].error_types))


def _meta(run_dir: Path, judge_writer: Writer, inputs: dict[str, Input], moment) -> dict[str, Any]:
    records = read_records(run_dir)
    judgements = counted_judgements(current_judgements(read_judgements(run_dir), judge_writer), records)
    judged_cases = {_case(j) for j in judgements}
    judged_records = [r for r in records if _case(r) in judged_cases]
    # Copies only among the texts that were judged: with --sample, the rest were not sampled.
    eligible = _choose(records, inputs, judge_writer, None, distinct=False, warn=False)
    judged_texts = {_text(r) for r in eligible if _case(r) in judged_cases}
    before_copies = sum(_text(r) in judged_texts for r in eligible)
    failed = sum(j["status"] != "ok" for j in judgements)
    return {
        "run": Path(run_dir).resolve().name,
        "date": moment.strftime("%Y-%m-%d %H:%M"),
        "judge": f"{judge_writer.name}" + (" (Claude)" if judge_writer.backend == "claude" else " (local)"),
        "result_type": one_result_type(inputs),
        "judge_prompt": judge_prompt_version(one_result_type(inputs)),
        "code": h.code_version(),
        "replies_from": f"run {Path(run_dir).resolve().name} (replies written up to {h.replies_written(run_dir)}); "
                        f"writers {h.writers_line(judged_records)}; {h.run_settings(run_dir)}",
        "inputs": h.inputs_line(judged_records),
        "judged": len(judgements),
        "before_copies": before_copies,
        "failed": failed,
    }


def _header(meta: dict[str, Any]) -> list[str]:
    return h.header(f"Layer 2 report (LLM judge): {meta['run']}", [
        ("Date", meta["date"]),
        ("Result type", meta["result_type"]),
        ("Judge", f"{meta['judge']}, prompt version {meta['judge_prompt']}"),
        ("Code", meta["code"]),
        ("Replies from", meta["replies_from"]),
        ("Inputs", meta["inputs"]),
        ("Judged", f"{meta['judged']} distinct replies ({meta['before_copies']} before removing copies); "
                   f"{meta['failed']} judge calls failed"),
    ])


def _per_reply_table(summary: dict[str, Any], by: tuple[str, str] = BY_AUDIENCE) -> list[str]:
    title = "## Errors per reply" + (", by input" if by == BY_INPUT else "")
    lines = [title, "",
             f"| {LABELS[by[0]]} | {LABELS[by[1]]} | Replies | Statements | Errors | Per reply | Contradicted | Not in facts "
             "| Main types |", "|---|---|---|---|---|---|---|---|---|"]
    for (first, second), row in summary["rows"].items():
        v = row["verdicts"]
        per_reply = f"{row['errors'] / row['judged']:.1f}" if row["judged"] else "-"
        types = ", ".join(f"{t} {n}" for t, n in Counter(row["error_types"]).most_common(3)) or "-"
        lines.append(f"| {first} | {second} | {row['judged']} | {row['statements']} | {row['errors']} "
                     f"| {per_reply} | {v.get('contradicted', 0)} | {v.get('not_in_facts', 0)} | {types} |")
    return lines + [""]


def _type_counts(summary: dict[str, Any]) -> Counter:
    total: Counter = Counter()
    for row in summary["rows"].values():
        total.update(row["error_types"])
    return total


def _types_table(summary: dict[str, Any], examples: dict[str, dict[str, Any]] | None,
                 result_type: str = "evaluation") -> list[str]:
    total = _type_counts(summary)
    head = "| Type | Count |" + (" Example (statement → what the facts say) |" if examples is not None else "")
    lines = ["## Errors by type", "", head, "|---|---|" + ("---|" if examples is not None else "")]
    for t, n in sorted(total.items(), key=lambda item: (-item[1], _type_order(result_type).get(item[0], 99))):
        row = f"| {t} | {n} |"
        if examples is not None:
            example = examples.get(t)
            text = f'"{example["statement"]}" → {example["explanation"]}' if example else "-"
            row += f" {h.cell(text)} |"
        lines.append(row)
    return lines + [""]


def _examples(judgements: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The first error statement of each type."""
    found: dict[str, dict[str, Any]] = {}
    for j in judgements:
        for s in j["statements"] or []:
            if s["verdict"] != "supported" and (s["type"] or "untyped") not in found:
                found[s["type"] or "untyped"] = s
    return found


def _type_order(result_type: str) -> dict[str, int]:
    return {t: i for i, t in enumerate(RESULT_TYPES[result_type].error_types)}


def write_judge_reports(run_dir: Path, judge_writer: Writer, inputs: dict[str, Input | Path]) -> list[Path]:
    """The full report (holds reply text), a counts-only report, and counts-only JSON."""
    run_dir = Path(run_dir)
    inputs = {name: as_input(item) for name, item in inputs.items()}
    result_type = one_result_type(inputs)
    moment = h.now()
    judgements = counted_judgements(current_judgements(read_judgements(run_dir), judge_writer),
                                    read_records(run_dir))
    summary = summarise_judgements(judgements)
    summary_by_input = summarise_judgements(judgements, BY_INPUT)
    by_input = _per_reply_table(summary_by_input, BY_INPUT)
    meta = _meta(run_dir, judge_writer, inputs, moment)
    head = _header(meta)

    hand = []
    for title, items in ((f"Type \"other\" ({len(summary['other'])})", summary["other"]),
                         (f"Not in the facts ({len(summary['not_in_facts'])})", summary["not_in_facts"])):
        hand += [f"### {title}", ""]
        hand += [f"- {w} / {a} / {field}: {h.cell(text)}" for w, a, field, text in items] or ["None."]
        hand += [""]
    full = [*head, *_per_reply_table(summary), *by_input, *_types_table(summary, _examples(judgements), result_type),
            how_to_read(result_type), "## To read by hand", "", *hand]
    counts = [*head, *_per_reply_table(summary), *by_input, *_types_table(summary, None, result_type), how_to_read(result_type),
              f"The full report lists {len(summary['other'])} statements of type other and "
              f"{len(summary['not_in_facts'])} not in the facts, with their text. It stays in runs/.", ""]

    stem = f"layer2_judge_{judge_writer.name.replace(':', '-').replace('/', '-')}"
    reports = h.reports_dir(run_dir)
    paths = [reports / f"{stem}.md", reports / f"{stem}_counts.md", reports / f"{stem}.json"]
    paths[0].write_text("\n".join(full))
    paths[1].write_text("\n".join(counts))
    paths[2].write_text(json.dumps({
        "meta": meta,
        "rows": [{"writer": w, "audience": a, **row} for (w, a), row in summary["rows"].items()],
        "rows_by_input": [{"writer": w, "input": i, **row} for (w, i), row in summary_by_input["rows"].items()],
        "error_types": dict(_type_counts(summary)),
        "other_count": len(summary["other"]), "not_in_facts_count": len(summary["not_in_facts"]),
    }, indent=2))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--judge", required=True, help="one model; anthropic:<model> goes to Claude")
    parser.add_argument("--sample", type=int, default=None, help="judge at most this many replies")
    parser.add_argument("--report-only", action="store_true", help="write the reports without calling the judge")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    judges = parse_writers(args.judge)
    if len(judges) != 1 or not judges[0].name:
        parser.error("--judge takes exactly one model name")
    records = read_records(args.run_dir)
    if not records:
        parser.error(f"no replies in {args.run_dir}")
    inputs = {name: INPUTS[name] for name in {r["input"] for r in records} if name in INPUTS}
    result_type = one_result_type(inputs)

    def make_client(writer: Writer) -> OpenAICompatibleClient:
        return OpenAICompatibleClient(writer_config(writer, 0.0, judge_schema(result_type), max_tokens=MAX_TOKENS))

    if not args.report_only:
        judge(args.run_dir, inputs, judges[0], make_client, sample=args.sample)
    full, counts, data = write_judge_reports(args.run_dir, judges[0], inputs)
    print(full.read_text())
    print(f"Wrote {full.name} (holds reply text: keep it in runs/), and {counts.name} and {data.name} "
          "(counts only: safe to share).")


if __name__ == "__main__":
    main()
