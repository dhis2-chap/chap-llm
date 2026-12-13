"""Eval harness, layer 2, discovery: an LLM judge reads each reply against its facts (CLIM-2178).

    uv run python -m evals.judge evals/runs/layer1 --judge anthropic:claude-sonnet-5-5 --sample 30

The judge splits a reply into statements, one claim each, and gives every statement a
verdict (supported, contradicted, not_in_facts) and, if it is not supported, a type. The
type list is open: "other" plus a description, so we can find kinds of error we have not
defined before we fix the list. Numbers are left to layer 1.

Rules: a model never judges its own replies; Claude judges only approved example inputs;
only replies that parsed are judged. Writes evals/runs/<name>/judgements.jsonl (resumable)
and judge_report.md. Both hold reply text: runs/ is gitignored. See evals/README.md.
"""

from __future__ import annotations

import argparse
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

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.check.parse import parse_reply
from chap_llm.facts import build_evaluation_facts
from chap_llm.llm.client import LLMClient, LLMError, OpenAICompatibleClient, ReplyCutOff
from chap_llm.llm.example_data import file_sha256
from chap_llm.prompt._shared import FACT_GLOSSARY
from evals.inputs import INPUTS
from evals.run import _end_with_newline, _read, _require_approved_for_claude, read_records
from evals.writers import Writer, parse_writers, writer_config

JUDGEMENTS = "judgements.jsonl"
REPORT = "judge_report.md"
VERDICTS = ("supported", "contradicted", "not_in_facts")
TYPES = ("status", "direction", "reason", "unsupported", "judged_unknown", "overgeneralised", "other")
MAX_TOKENS = 4000  # a reply has 15-30 statements, each with a short explanation

JUDGE_RULES = """\
Rules:
- Go through the summary and every section body. Split the text into statements, one claim each.
- Give each statement a verdict: "supported" (the facts say this), "contradicted" (the facts say
  something different), or "not_in_facts" (the facts say nothing about it, so it cannot be checked).
- Ignore numbers: another check has already verified every number. Judge what the words claim.
- Ignore style, tone and anything left out.
- For every statement that is not supported, give a type:
  "status": a status or level that differs from the facts (for example "low" when the facts say high),
  "direction": the wrong direction (for example over- instead of underestimates),
  "reason": a wrong cause or explanation for a fact,
  "unsupported": a claim the facts do not back up,
  "judged_unknown": says something could not be judged when the facts judge it,
  "overgeneralised": true for a part but said of the whole (for example "the intervals are
    miscalibrated" when only one of the two intervals is),
  "other": any other kind of problem; then describe the kind of problem in a few words.
- "field" is where the statement is: "summary" or "sections.<n>.body", counting from 0.
- "fact" is the path of the fact it concerns, such as "outbreak_detection.sensitivity_status", or null.
- For a supported statement, "type" and "explanation" are null. Otherwise "explanation" says
  briefly what the facts say instead.
"""

JUDGE_SYSTEM = f"""\
You check an explanation of a disease-forecast evaluation against the facts it was written from.
The facts were computed by code and are correct. Find every statement in the explanation that the
facts do not support.

{FACT_GLOSSARY}
{JUDGE_RULES}
Return only JSON: {{"statements": [{{"field": ..., "statement": ..., "verdict": ..., "type": ...,
"fact": ..., "explanation": ...}}]}}
"""

MakeJudgeClient = Callable[[Writer], ContextManager[LLMClient]]


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    statement: str
    verdict: Literal[VERDICTS]
    type: Literal[TYPES] | None
    fact: str | None
    explanation: str | None


class JudgeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statements: list[Statement]


def judge_schema() -> dict[str, Any]:
    """The JSON schema sent as response_format (strict): every field required, nulls allowed."""
    nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    item = {
        "type": "object",
        "properties": {
            "field": {"type": "string"},
            "statement": {"type": "string"},
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "type": {"anyOf": [{"type": "string", "enum": list(TYPES)}, {"type": "null"}]},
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


def judge_messages(facts: dict[str, Any], explanation: dict[str, Any]) -> tuple[str, str]:
    """The facts and the reply (summary and sections; caveats are written by code)."""
    reply = {"summary": explanation.get("summary"), "sections": explanation.get("sections", [])}
    user = ("Facts:\n" + json.dumps(facts, indent=2, ensure_ascii=False)
            + "\n\nExplanation:\n" + json.dumps(reply, indent=2, ensure_ascii=False))
    return JUDGE_SYSTEM, user


def judge(run_dir: Path, inputs: dict[str, Path], judge_writer: Writer, make_client: MakeJudgeClient,
          sample: int | None = None) -> None:
    run_dir = Path(run_dir)
    _require_approved_for_claude(inputs, [judge_writer])
    path = run_dir / JUDGEMENTS
    done, dropped = _read(path)
    if dropped:
        path.write_text("".join(json.dumps(record) + "\n" for record in done))
    _end_with_newline(path)
    done_keys = {_key(record) for record in done}

    todo = [r for r in _choose(read_records(run_dir), inputs, judge_writer, sample)
            if _key(r, judge_writer.name) not in done_keys]
    if not todo:
        return
    with make_client(judge_writer) as client:
        for record in todo:
            facts = _facts(inputs[record["input"]], record["audience"])
            outcome = _one_judgement(client, facts, _explanation(record))
            with path.open("a") as f:
                f.write(json.dumps({
                    **{k: record[k] for k in ("input", "input_sha256", "audience", "writer", "repeat")},
                    "judge": judge_writer.name, "judge_backend": judge_writer.backend, **outcome,
                }) + "\n")
            print(f"{judge_writer.name} judged {record['writer']} {record['audience']} "
                  f"{record['input']} #{record['repeat']}: {outcome['status']}", flush=True)


def _choose(records: list[dict[str, Any]], inputs: dict[str, Path], judge_writer: Writer,
            sample: int | None) -> list[dict[str, Any]]:
    """Replies that parsed, by other writers, to the current input files, each distinct
    text once. With a sample,
    take one from each (writer, audience, input) group in turn, so every group is covered."""
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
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
        text = (record["writer"], record["audience"], record["input"], record["reply"])
        if text in seen:  # a repeat that copied an earlier text (temperature 0): judged once
            continue
        seen.add(text)
        groups[(record["writer"], record["audience"], record["input"])].append(record)
    if older:
        warnings.warn(f"{older} replies to an older version of an input file (or an unknown input) are skipped.")
    in_turn = [r for row in zip_longest(*groups.values()) for r in row if r is not None]
    return in_turn if sample is None else in_turn[:sample]


def _explanation(record: dict[str, Any]) -> dict[str, Any]:
    """The reply as the output check read it (for example without a ```json fence)."""
    return parse_reply(record["reply"], record["audience"]).explanation.model_dump()


@cache
def _facts(path: Path, audience: str) -> dict[str, Any]:
    return build_evaluation_facts(load_evaluation(path), audience)


def _one_judgement(client: LLMClient, facts: dict[str, Any], explanation: dict[str, Any]) -> dict[str, Any]:
    system, user = judge_messages(facts, explanation)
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
            parsed = JudgeReply.model_validate_json(answer)
        except ValidationError as exc:
            outcome |= {"status": "invalid", "error": f"{exc.error_count()} schema errors", "raw": answer}
        else:
            outcome |= {"status": "ok", "statements": [s.model_dump() for s in parsed.statements]}
    outcome["duration_ms"] = int((time.perf_counter() - started) * 1000)
    return outcome


def _key(record: dict[str, Any], judge_name: str | None = None) -> tuple:
    return (record["input"], record["input_sha256"], record["audience"], record["writer"], record["repeat"],
            judge_name or record["judge"])


def read_judgements(run_dir: Path) -> list[dict[str, Any]]:
    return _read(Path(run_dir) / JUDGEMENTS)[0]


# ── the discovery summary ─────────────────────────────────────────────────────

def summarise_judgements(judgements: list[dict[str, Any]]) -> dict[str, Any]:
    """Per (writer, audience): verdict counts, errors, and error types. An error is a
    contradicted or a not_in_facts statement: the discovery run showed not_in_facts holds
    wrong and made-up claims. Every "other" problem and every not_in_facts statement is
    listed, to read by hand."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for judgement in judgements:
        groups[(judgement["writer"], judgement["audience"])].append(judgement)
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
            "error_types": dict(Counter(s["type"] for s in errors)),
        }
        other += [(*key, s["field"], s["explanation"]) for s in statements if s["type"] == "other"]
        not_in_facts += [(*key, s["field"], s["statement"]) for s in statements if s["verdict"] == "not_in_facts"]
    return {"rows": rows, "other": other, "not_in_facts": not_in_facts}


def to_markdown(summary: dict[str, Any]) -> str:
    lines = ["| Writer | Audience | Distinct replies judged | Not judged | Statements | Errors | Contradicted "
             "| Not in facts | Errors by type |", "|---|---|---|---|---|---|---|---|---|"]
    for (writer, audience), row in summary["rows"].items():
        v = row["verdicts"]
        types = ", ".join(f"{t} {n}" for t, n in Counter(row["error_types"]).most_common()) or "-"
        lines.append(f"| {writer} | {audience} | {row['judged']} | {row['invalid']} | {row['statements']} "
                     f"| {row['errors']} | {v.get('contradicted', 0)} | {v.get('not_in_facts', 0)} | {types} |")
    lines += ["", "Errors: contradicted and not-in-facts statements. Each distinct reply text is judged once."]
    for title, items in (("Problems of type other", summary["other"]),
                         ("Statements not in the facts", summary["not_in_facts"])):
        lines += ["", f"## {title}", ""]
        lines += [f"- {w} / {a} / {field}: {text}" for w, a, field, text in items] or ["None."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--judge", required=True, help="one model; anthropic:<model> goes to Claude")
    parser.add_argument("--sample", type=int, default=None, help="judge at most this many replies")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    judges = parse_writers(args.judge)
    if len(judges) != 1 or not judges[0].name:
        parser.error("--judge takes exactly one model name")
    records = read_records(args.run_dir)
    if not records:
        parser.error(f"no replies in {args.run_dir}")
    inputs = {name: INPUTS[name] for name in {r["input"] for r in records} if name in INPUTS}

    def make_client(writer: Writer) -> OpenAICompatibleClient:
        return OpenAICompatibleClient(writer_config(writer, 0.0, judge_schema(), max_tokens=MAX_TOKENS))

    judge(args.run_dir, inputs, judges[0], make_client, sample=args.sample)
    text = to_markdown(summarise_judgements(read_judgements(args.run_dir)))
    (args.run_dir / REPORT).write_text(text)
    print(f"\nWrote {args.run_dir / REPORT} (holds reply text: keep it in runs/).")


if __name__ == "__main__":
    main()
