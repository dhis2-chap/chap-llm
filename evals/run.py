"""Eval harness, step 1: generate replies and run the output check on each (CLIM-2178).

    uv run python -m evals.run --writers qwen2.5:3b,phi4-mini,anthropic:claude-sonnet-5-5 --inputs laos_small,lao_large --repeats 5 --name 2026-12-12_naive_model

For every input x audience x writer x repeat it builds the prompt, calls the writer, runs
the output check, and appends one JSON line to evals/runs/<name>/replies.jsonl. A
stopped run continues where it stopped: what is already saved is not called again, and
a run folder only takes one setting (temperature, schema): resuming with others stops.
Then run evals/report.py on the folder. See evals/README.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from functools import cache
from pathlib import Path
from typing import Any, Callable, ContextManager

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.check import check_reply
from chap_llm.check.schema import explanation_json_schema
from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts import build_evaluation_facts
from chap_llm.llm.client import EmptyReply, LLMClient, LLMError, OpenAICompatibleClient, ReplyCutOff
from chap_llm.llm.example_data import file_sha256, is_approved_example
from chap_llm.prompt import build_prompt
from evals.inputs import APPROVED_LIST, INPUTS, RUNS
from evals.writers import Writer, parse_writers, writer_config

REPLIES = "replies.jsonl"
SETTINGS = "settings.json"

# Gives a client for a writer and an audience (the reply schema depends on the audience).
MakeClient = Callable[[Writer, str], ContextManager[LLMClient]]


def run(
    out_dir: Path,
    inputs: dict[str, Path],
    audiences: list[str],
    writers: list[Writer],
    repeats: int,
    make_client: MakeClient,
    temperature: float = 0.0,
    constrained_json: bool = False,
) -> None:
    """Generate and check the replies that are not saved yet."""
    out_dir = Path(out_dir)
    require_approved_for_claude(inputs, writers)
    _require_same_settings(out_dir, {"temperature": temperature, "constrained_json": constrained_json})
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    records, dropped = read_jsonl(out_dir / REPLIES)
    if dropped:  # rewrite without the broken line, so the next record starts on a new line
        (out_dir / REPLIES).write_text("".join(json.dumps(record) + "\n" for record in records))
    end_with_newline(out_dir / REPLIES)
    done = {_key(record) for record in records if record["status"] != "error"}  # failed calls are tried again

    for writer in writers:
        for audience in audiences:
            todo = [
                (name, repeat)
                for name in inputs
                for repeat in range(1, repeats + 1)
                if (name, hashes[name], audience, writer.name, repeat) not in done
            ]
            if not todo:
                continue
            with make_client(writer, audience) as client:
                for name, repeat in todo:
                    facts, system, user = _prompt(inputs[name], audience)
                    record = {
                        "input": name, "input_sha256": hashes[name], "audience": audience,
                        "writer": writer.name, "backend": writer.backend, "repeat": repeat,
                        "temperature": None if writer.backend == "claude" else temperature,
                        "constrained_json": constrained_json,
                    }
                    record |= _one_reply(client, system, user, audience, facts)
                    _append(out_dir, record)
                    print(f"{writer.name} {audience} {name} #{repeat}: {record['status']}", flush=True)


def read_records(out_dir: Path) -> list[dict[str, Any]]:
    """The saved records. A half-written last line (the run was killed while writing) is
    left out with a warning; a broken line anywhere else is an error."""
    return read_jsonl(Path(out_dir) / REPLIES)[0]


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], bool]:
    if not path.exists():
        return [], False
    lines = [(number, line) for number, line in enumerate(path.read_text().splitlines(), start=1) if line.strip()]
    records = []
    for index, (number, line) in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index < len(lines) - 1:
                raise ValueError(f"{path}: line {number} is not valid JSON.") from None
            warnings.warn(f"{path}: a half-written last line was dropped (the run was stopped while writing).")
            return records, True
    return records, False


def end_with_newline(path: Path) -> None:
    """Stopped after a record was written but before its newline: the line is valid and
    kept, but the next record must not be glued onto it."""
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("a") as f:
            f.write("\n")


def _require_same_settings(out_dir: Path, settings: dict[str, Any]) -> None:
    """One run folder, one setting: otherwise the report mixes, say, temperature 0 and 0.7."""
    path = out_dir / SETTINGS
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != settings:
            sys.exit(f"STOPPED: {out_dir} was made with other settings ({saved}). Use a new --name.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings))


def require_approved_for_claude(inputs: dict[str, Path], writers: list[Writer]) -> None:
    """Claude is an external service: every input must be on the approved example list
    (privacy rule, ARCHITECTURE.md). Checked before anything is called or written."""
    if not any(writer.backend == "claude" for writer in writers):
        return
    for name, path in inputs.items():
        if not is_approved_example(path, APPROVED_LIST):
            sys.exit(
                f"STOPPED: nothing was sent. Input '{name}' is not on the approved example list "
                f"({APPROVED_LIST.name}). Claude may only get approved example data."
            )


@cache
def _prompt(path: Path, audience: str) -> tuple[dict[str, Any], str, str]:
    facts = build_evaluation_facts(load_evaluation(path), audience)
    system, user = build_prompt(facts, audience)
    return facts, system, user


def _one_reply(client: LLMClient, system: str, user: str, audience: str, facts: dict[str, Any]) -> dict[str, Any]:
    outcome: dict[str, Any] = {"reply": None, "problems": [], "failed_steps": [], "error": None}
    started = time.perf_counter()
    try:
        reply = client.complete(system, user)
    except ReplyCutOff as exc:
        outcome |= {"status": "cut_off", "reply": exc.partial_reply, "error": str(exc)}
    except EmptyReply as exc:  # the model answered with nothing: counted against it
        outcome |= {"status": "empty", "error": str(exc)}
    except LLMError as exc:  # the call itself failed (server down, timeout): not counted
        outcome |= {"status": "error", "error": str(exc)}
    else:
        outcome["duration_ms"] = int((time.perf_counter() - started) * 1000)  # the model only, not the check
        result = check_reply(reply, audience, facts)
        outcome |= {"status": result.status, "reply": reply, "problems": result.problems,
                    "failed_steps": result.failed_steps}
    outcome.setdefault("duration_ms", int((time.perf_counter() - started) * 1000))
    return outcome


def _key(record: dict[str, Any]) -> tuple:
    return (record["input"], record["input_sha256"], record["audience"], record["writer"], record["repeat"])


def _append(out_dir: Path, record: dict[str, Any]) -> None:
    with (out_dir / REPLIES).open("a") as f:
        f.write(json.dumps(record) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--writers", required=True,
                        help="comma-separated Ollama model names; anthropic:<model> goes to Claude")
    parser.add_argument("--name", required=True, help="the run folder under evals/runs/, as date and the Chap model or purpose, e.g. 2026-12-12_naive_model (laos_small and lao_large are both naive-model inputs)")
    parser.add_argument("--inputs", default=",".join(INPUTS), help=f"comma-separated, from: {', '.join(INPUTS)}")
    parser.add_argument("--audiences", default=",".join(AUDIENCES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0, help="local writers only; Claude rejects it")
    parser.add_argument("--constrained-json", action="store_true", help="send the reply JSON schema")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    input_names = [name.strip() for name in args.inputs.split(",") if name.strip()]
    audiences = [name.strip() for name in args.audiences.split(",") if name.strip()]
    if unknown := [name for name in input_names if name not in INPUTS]:
        parser.error(f"unknown input(s): {', '.join(unknown)}. Choose from: {', '.join(INPUTS)}")
    if unknown := [name for name in audiences if name not in AUDIENCES]:
        parser.error(f"unknown audience(s): {', '.join(unknown)}. Choose from: {', '.join(AUDIENCES)}")
    inputs = {name: INPUTS[name] for name in input_names}
    writers = parse_writers(args.writers)
    if not writers:
        parser.error("no writers given in --writers")
    if any(not writer.name for writer in writers):
        parser.error("a writer in --writers has no model name (write anthropic:<model>)")
    for writer in writers:  # a missing API key stops here, not after hours of local writers
        writer_config(writer, args.temperature)

    def make_client(writer: Writer, audience: str) -> OpenAICompatibleClient:
        schema = explanation_json_schema(audience) if args.constrained_json else None
        return OpenAICompatibleClient(writer_config(writer, args.temperature, schema))

    run(RUNS / args.name, inputs, audiences, writers, args.repeats, make_client,
        temperature=args.temperature, constrained_json=args.constrained_json)
    print(f"Done. Next: uv run python -m evals.report {RUNS / args.name}")


if __name__ == "__main__":
    main()
