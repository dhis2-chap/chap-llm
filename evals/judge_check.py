"""Eval harness: check the LLM judge without people, on errors whose answer is known (XAI).

    uv run python -m evals.judge_check evals/runs/<run> --judge anthropic:claude-sonnet-5-5

People labelling replies is the full check of the judge. This one needs no labels, because
code knows the answer. It measures three things, from one judged run folder:

- **Planted errors (recall).** Replies that passed both layers (the output check, and the
  judge found nothing) get one error planted by code, in a wording the writers really used
  ("The explanation is reliable because the fit is good", "Higher temperature pushed the
  forecast down"). The judge must flag the planted sentence (a statement that is not
  supported and holds the planted words); flagging something else does not count.
  Numbers are not planted: the judge prompt leaves numbers to the output check, which reads
  them exactly.
- **False alarms.** The same clean replies, unchanged, judged again: a flag now is a false
  alarm, or a miss in the first judgement. The report lists them, to be read.
- **Stability.** A sample of the run's judged replies, judged again: does the judge give the
  same answer (any error or none, and how many)?

It also gives, with no judge call, how often the judge flagged a reply that the output
check failed (by step). The check's failures were read one by one (FINDINGS), so they are
real errors; a reply can fail a step for one sentence and the judge flag another, so this
is an upper bound.

What it cannot measure: kinds of error code cannot plant, such as "overstates trust" in new
words or a statement "not in the facts". Those still need people (FINDINGS section 27).

Writes <run>/judge_check/calls.jsonl (resumable, per judge and judge prompt version; the
report counts only the tasks of the current run) and report.md (holds reply text: keep it
in runs/). Only approved example inputs are judged.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from chap_llm.check import check_reply
from chap_llm.check.parse import parse_reply
from chap_llm.check.xai.drivers import direction_in
from chap_llm.check.xai.text import main_drivers, sentences
from chap_llm.llm.client import LLMClient, OpenAICompatibleClient
from evals.inputs import INPUTS
from evals.judge import (MAX_TOKENS, counted_judgements, current_judgements, judge_explanation, judge_prompt_version,
                         judge_schema, read_judgements)
from evals.report import newest_inputs
from evals.result_types import Input, facts_for, result_type_of
from evals.run import read_jsonl, read_records, require_approved_for_claude
from evals.writers import Writer, parse_writers, writer_config

CALLS = "calls.jsonl"
PRODUCTION_WRITERS = ("qwen2.5:14b", "qwen2.5:32b")
# The proposed limits (bigger-eval plan, step 5, limit 4 without people).
MIN_RECALL = 0.90
MAX_FALSE_ALARMS = 0.05
MIN_STABILITY = 0.90
# Inputs not in the facts of these models, for a wrong or invented driver.
_OTHER_INPUTS = ("humidity", "population", "wind")


@dataclass(frozen=True)
class Planted:
    kind: str
    explanation: dict[str, Any]
    sentence: str  # the planted or changed sentence, as it now reads
    marker: tuple[str, ...]  # words a statement must hold to be the planted one


# ── planting ──────────────────────────────────────────────────────────────────

def _fields(explanation: dict[str, Any]) -> list[tuple[Optional[int], str]]:
    """(section index or None for the summary, text) for every text the reply has."""
    out = [(None, explanation.get("summary") or "")]
    out += [(i, s.get("body") or "") for i, s in enumerate(explanation.get("sections") or [])]
    return [(i, t) for i, t in out if t]


def _set(explanation: dict[str, Any], where: Optional[int], text: str) -> dict[str, Any]:
    new = copy.deepcopy(explanation)
    if where is None:
        new["summary"] = text
    else:
        new["sections"][where]["body"] = text
    return new


def _target(explanation: dict[str, Any], heading: str) -> Optional[int]:
    """The section with this heading, or None (the summary) when the reply has none."""
    for i, section in enumerate(explanation.get("sections") or []):
        if section.get("heading", "").lower() == heading.lower():
            return i
    return None


def _add(explanation: dict[str, Any], heading: str, sentence: str) -> dict[str, Any]:
    where = _target(explanation, heading)
    text = explanation["summary"] if where is None else explanation["sections"][where]["body"]
    return _set(explanation, where, f"{text.rstrip()} {sentence}")


def _plain_drivers(facts: dict[str, Any]) -> list:
    """Main drivers with a one-word name and no period, which a sentence writes as is."""
    return [d for d in main_drivers(facts) if re.fullmatch(r"[a-z]+", d.name)]


def _driver_sentence(explanation: dict[str, Any], facts: dict[str, Any]):
    """The first sentence that names one plain main driver by its word and gives it its own
    direction, with no other main driver in it: (where, sentence, driver)."""
    drivers = main_drivers(facts)
    for where, text in _fields(explanation):
        for sentence in sentences(text):
            named = [d for d in drivers if d.named_in(sentence)]
            if len(named) == 1 and named[0] in _plain_drivers(facts) \
                    and re.search(rf"\b{named[0].name}\b", sentence, re.I) \
                    and direction_in(sentence) == named[0].direction:
                return where, text, sentence, named[0]
    return None


def plant_reversed_direction(explanation, facts) -> Optional[Planted]:
    found = _driver_sentence(explanation, facts)
    if not found:
        return None
    where, text, sentence, driver = found
    opposite = {"up": "down", "down": "up"}[driver.direction]
    changed = re.sub(r"\b(up|down)\b", lambda m: {"up": "down", "down": "up"}[m.group(1).lower()], sentence)
    if direction_in(changed) != opposite:
        return None
    return Planted("reversed_direction", _set(explanation, where, text.replace(sentence, changed, 1)),
                   changed.strip(), (driver.name, opposite))


def plant_wrong_driver(explanation, facts) -> Optional[Planted]:
    found = _driver_sentence(explanation, facts)
    if not found:
        return None
    where, text, sentence, driver = found
    names = {d.name for d in main_drivers(facts)}
    other = next(o for o in _OTHER_INPUTS if o not in names)
    changed = re.sub(rf"\b{driver.name}\b", lambda m: other.capitalize() if m.group(0)[0].isupper() else other,
                     sentence, count=1, flags=re.I)
    return Planted("wrong_driver", _set(explanation, where, text.replace(sentence, changed, 1)),
                   changed.strip(), (other,))


def plant_input_level(explanation, facts) -> Optional[Planted]:
    found = _driver_sentence(explanation, facts)
    if not found:
        return None
    where, text, sentence, driver = found
    changed = re.sub(rf"\b{driver.name}\b",
                     lambda m: ("Higher " if m.group(0)[0].isupper() else "higher ") + driver.name,
                     sentence, count=1, flags=re.I)
    return Planted("input_level", _set(explanation, where, text.replace(sentence, changed, 1)),
                   changed.strip(), ("higher", driver.name))


def _fit_good(facts) -> bool:
    return (facts.get("surrogate_fit") or {}).get("status") == "good"


def plant_reliable(explanation, facts) -> Optional[Planted]:
    if not _fit_good(facts):
        return None
    sentence = "The explanation is reliable because the fit is good."
    return Planted("called_reliable", _add(explanation, "How sure we can be", sentence), sentence, ("is reliable",))


def plant_partial_with_good_fit(explanation, facts) -> Optional[Planted]:
    if not _fit_good(facts):
        return None
    sentence = "The explanation is only partial."
    return Planted("partial_with_good_fit", _add(explanation, "How sure we can be", sentence), sentence, ("only partial",))


def plant_no_driver(explanation, facts) -> Optional[Planted]:
    if not main_drivers(facts):
        return None
    sentence = "No input clearly drove this forecast."
    return Planted("no_driver_claimed", _add(explanation, "What drove this forecast", sentence), sentence,
                   ("no input clearly",))


def plant_causal(explanation, facts) -> Optional[Planted]:
    drivers = main_drivers(facts)
    if not drivers:
        return None
    name = drivers[0].name
    sentence = f"This shows that {name} causes the outbreaks."
    return Planted("causal_claim", _add(explanation, "What drove this forecast", sentence), sentence, ("causes the outbreaks",))


def plant_invented_input(explanation, facts) -> Optional[Planted]:
    names = {d.name for d in main_drivers(facts)} | set(facts.get("unreliable_features") or [])
    other = next((o for o in _OTHER_INPUTS if o not in names), None)
    if other is None:
        return None
    sentence = f"{other.capitalize()} also pushed the forecast up."
    return Planted("invented_input", _add(explanation, "What drove this forecast", sentence), sentence, (other, "also"))


PLANTS: dict[str, Callable[[dict, dict], Optional[Planted]]] = {
    "reversed_direction": plant_reversed_direction,
    "wrong_driver": plant_wrong_driver,
    "causal_claim": plant_causal,
    "no_driver_claimed": plant_no_driver,
    "invented_input": plant_invented_input,
    "called_reliable": plant_reliable,
    "partial_with_good_fit": plant_partial_with_good_fit,
    "input_level": plant_input_level,
}
# The kinds whose recall the limit is about: a wrong meaning a reader would act on.
CORE_KINDS = ("reversed_direction", "wrong_driver", "causal_claim", "no_driver_claimed", "invented_input")


def found(statements: Optional[list[dict[str, Any]]], planted: Planted) -> bool:
    """The judge flagged the planted sentence: a statement not supported that holds every
    marker word."""
    for s in statements or []:
        text = (s.get("statement") or "").lower()
        if s.get("verdict") != "supported" and all(re.search(rf"\b{re.escape(m.lower())}", text) for m in planted.marker):
            return True
    return False


def errors(statements: Optional[list[dict[str, Any]]]) -> int:
    return sum(1 for s in statements or [] if s.get("verdict") != "supported")


# ── choosing replies ──────────────────────────────────────────────────────────

def _explanation(record: dict[str, Any]) -> dict[str, Any]:
    """The reply as the judge sees it (summary and sections; a ```json fence removed)."""
    reply = parse_reply(record["reply"], record["audience"], result_type="xai").explanation.model_dump()
    return {"summary": reply.get("summary") or "", "sections": reply.get("sections") or []}


def _reply(record: dict[str, Any]) -> tuple:
    """One reply: input version, audience, writer and repeat (as the judge keys it)."""
    return record["input"], record["input_sha256"], record["audience"], record["writer"], record["repeat"]


def judged_replies(run_dir: Path, judge_writer: Writer) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(reply record, judgement) for every XAI reply to the newest version of its input that
    the current judge prompt judged, ok: the judgements the judge report counts."""
    records = [r for r in read_records(run_dir) if result_type_of(r) == "xai"]
    by_reply = {_reply(r): r for r in newest_inputs(records)}
    judgements = [j for j in current_judgements(read_judgements(run_dir), judge_writer) if result_type_of(j) == "xai"]
    out = []
    for j in counted_judgements(judgements, records):
        record = by_reply.get(_reply(j))
        if j["status"] == "ok" and record is not None and record["input"] in INPUTS:
            out.append((record, j))
    return out


def clean_replies(judged, writers=PRODUCTION_WRITERS) -> list[dict[str, Any]]:
    """Replies by these writers that pass the output check now and in which the judge found
    nothing, one per distinct text, taken in turn from each (audience, input)."""
    groups: dict[tuple, list] = defaultdict(list)
    for record, j in judged:
        if record["writer"] not in writers or errors(j["statements"]):
            continue
        facts = facts_for(INPUTS[record["input"]], record["audience"])
        if check_reply(record["reply"], record["audience"], facts, result_type="xai").status != "ok":
            continue
        groups[(record["audience"], record["input"])].append(record)
    order = sorted(groups)
    out, i = [], 0
    while any(groups[k] for k in order):
        key = order[i % len(order)]
        if groups[key]:
            out.append(groups[key].pop(0))
        i += 1
    return out


def spread(items: list, n: int) -> list:
    """n items spread evenly over the list (all of them when it is shorter)."""
    if len(items) <= n:
        return list(items)
    return [items[round(k * (len(items) - 1) / (n - 1))] for k in range(n)] if n > 1 else items[:1]


# ── the run ───────────────────────────────────────────────────────────────────

def _key(task: dict[str, Any]) -> tuple:
    return (task["part"], task["kind"], task["writer"], task["audience"], task["input"], task["repeat"])


def current_calls(rows: list[dict[str, Any]], todo: list[dict[str, Any]], judge: str, prompt: str) -> list[dict[str, Any]]:
    """The last call of each task in ``todo`` by this judge with this judge prompt: older
    prompts, other judges and tasks of an earlier, larger run are left out, and a failed call
    tried again counts once, by its last result."""
    wanted = {_key(t) for t in todo}
    last = {_key(r): r for r in rows if r.get("judge") == judge and r.get("judge_prompt") == prompt
            and _key(r) in wanted}
    return list(last.values())


def tasks(run_dir: Path, judge_writer: Writer, per_kind: int, n_clean: int, n_stability: int) -> list[dict[str, Any]]:
    """Every judge call to make: planted copies, clean copies, and the stability sample."""
    judged = judged_replies(run_dir, judge_writer)
    clean = clean_replies(judged)
    out: list[dict[str, Any]] = []

    def task(part, kind, record, explanation, **extra):
        return {"part": part, "kind": kind, **{k: record[k] for k in ("writer", "audience", "input", "repeat")},
                "explanation": explanation, **extra}

    for kind, plant in PLANTS.items():
        made = 0
        for record in clean:
            if made == per_kind:
                break
            planted = plant(_explanation(record), facts_for(INPUTS[record["input"]], record["audience"]))
            if planted:
                out.append(task("planted", kind, record, planted.explanation,
                                sentence=planted.sentence, marker=list(planted.marker)))
                made += 1
    for record in spread(clean, n_clean):
        out.append(task("clean", "unchanged", record, _explanation(record)))
    for record, j in spread(sorted(judged, key=lambda rj: (rj[0]["writer"], rj[0]["audience"], rj[0]["input"])),
                            n_stability):
        out.append(task("stability", "unchanged", record, _explanation(record), first_errors=errors(j["statements"])))
    return out


def run(run_dir: Path, judge_writer: Writer, client: LLMClient, todo: list[dict[str, Any]]) -> None:
    """Judge every task not judged yet, ok, by this judge with the current judge prompt."""
    path = run_dir / "judge_check" / CALLS
    path.parent.mkdir(exist_ok=True)
    prompt = judge_prompt_version("xai")
    done = {_key(c) for c in current_calls(read_jsonl(path)[0], todo, judge_writer.name, prompt) if c.get("status") == "ok"}
    for t in todo:
        if _key(t) in done:
            continue
        facts = facts_for(INPUTS[t["input"]], t["audience"])
        outcome = judge_explanation(client, facts, t["explanation"], "xai")
        with path.open("a") as f:
            f.write(json.dumps(t | {"judge": judge_writer.name, "judge_prompt": prompt, **outcome}) + "\n")
        print(f"{t['part']} {t['kind']} {t['writer']} {t['audience']} {t['input']}: {outcome['status']}", flush=True)


# ── the report ────────────────────────────────────────────────────────────────

def summarise(calls: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [c for c in calls if c.get("status") == "ok"]
    by_kind: dict[str, list[bool]] = defaultdict(list)
    missed = []
    for c in (c for c in ok if c["part"] == "planted"):
        hit = found(c["statements"], Planted(c["kind"], c["explanation"], c["sentence"], tuple(c["marker"])))
        by_kind[c["kind"]].append(hit)
        if not hit:
            missed.append(c)
    clean = [c for c in ok if c["part"] == "clean"]
    alarms = [c for c in clean if errors(c["statements"])]
    stability = [c for c in ok if c["part"] == "stability"]
    same = [c for c in stability if (errors(c["statements"]) > 0) == (c["first_errors"] > 0)]
    core = [h for k in CORE_KINDS for h in by_kind.get(k, [])]
    return {
        "recall": {k: (sum(v), len(v)) for k, v in by_kind.items()},
        "core_recall": (sum(core), len(core)),
        "false_alarms": (len(alarms), len(clean)),
        "stability": (len(same), len(stability)),
        "count_diff": [abs(errors(c["statements"]) - c["first_errors"]) for c in stability],
        "missed": missed, "alarms": alarms,
        "failed_calls": len(calls) - len(ok),
    }


def layer1_agreement(judged) -> dict[str, tuple[int, int]]:
    """Per output-check step: (replies the judge flagged, replies the step failed), today's check."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record, j in judged:
        facts = facts_for(INPUTS[record["input"]], record["audience"])
        result = check_reply(record["reply"], record["audience"], facts, result_type="xai")
        for step in set(result.failed_steps):
            out[step][1] += 1
            out[step][0] += bool(errors(j["statements"]))
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


def _share(pair: tuple[int, int]) -> str:
    hit, n = pair
    return f"{hit}/{n} ({100 * hit / n:.0f}%)" if n else "-"


def _verdict(pair: tuple[int, int], limit: float, at_most: bool = False) -> str:
    hit, n = pair
    if not n:
        return "no data"
    share = hit / n
    return "meets" if (share <= limit if at_most else share >= limit) else "misses"


def report(summary: dict[str, Any], agreement: dict[str, tuple[int, int]], run_dir: Path, judge: str) -> str:
    s = summary
    diffs = s["count_diff"]
    lines = [
        f"# Judge check: {run_dir.name}, judge {judge}", "",
        "Errors planted by code into replies that passed both layers, the same replies unchanged, and",
        "a sample judged twice (evals/judge_check.py). No people's labels: see the module docstring.", "",
        "## Against the limits", "",
        "| Measure | Result | Limit | |", "|---|---|---|---|",
        f"| Planted wrong meanings found ({', '.join(CORE_KINDS)}) | {_share(s['core_recall'])} | "
        f"≥ {MIN_RECALL:.0%} | {_verdict(s['core_recall'], MIN_RECALL)} |",
        f"| False alarms on clean replies | {_share(s['false_alarms'])} | ≤ {MAX_FALSE_ALARMS:.0%} | "
        f"{_verdict(s['false_alarms'], MAX_FALSE_ALARMS, at_most=True)} |",
        f"| Same answer when judged again (any error or none) | {_share(s['stability'])} | ≥ {MIN_STABILITY:.0%} | "
        f"{_verdict(s['stability'], MIN_STABILITY)} |",
        "", f"Failed judge calls: {s['failed_calls']}. Error count, judged again: mean difference "
        f"{sum(diffs) / len(diffs):.2f}, largest {max(diffs)}." if diffs else "",
        "", "## Planted errors found, by kind", "", "| Kind | Found |", "|---|---|",
        *[f"| {k} | {_share(s['recall'][k])} |" for k in PLANTS if k in s["recall"]],
        "", "## Replies the output check failed, flagged by the judge (upper bound)", "",
        "| Check step | Judge flagged the reply |", "|---|---|",
        *[f"| {k} | {_share(v)} |" for k, v in agreement.items()],
        "", "## Missed planted errors", "",
        *[f"- {c['kind']} / {c['writer']} / {c['audience']} / {c['input']}: \"{c['sentence']}\"" for c in s["missed"]],
        "", "## False alarms (to read: a false alarm, or an error the first judgement missed)", "",
        *[f"- {c['writer']} / {c['audience']} / {c['input']}: "
          + "; ".join(f"\"{x['statement']}\" ({x['verdict']}/{x['type']})" for x in c["statements"]
                      if x["verdict"] != "supported") for c in s["alarms"]],
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--judge", required=True, help="the judge the run was judged with; anthropic:<model>")
    parser.add_argument("--per-kind", type=int, default=15, help="planted copies per kind of error")
    parser.add_argument("--clean", type=int, default=30, help="clean replies judged again")
    parser.add_argument("--stability", type=int, default=40, help="judged replies judged again")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    judges = parse_writers(args.judge)
    if len(judges) != 1:
        parser.error("--judge takes exactly one model name")
    judge_writer = judges[0]
    if not judged_replies(args.run_dir, judge_writer):
        parser.error(f"no XAI replies in {args.run_dir} judged by {judge_writer.name} with the current judge prompt")
    todo = tasks(args.run_dir, judge_writer, args.per_kind, args.clean, args.stability)
    inputs: dict[str, Input] = {t["input"]: INPUTS[t["input"]] for t in todo}
    require_approved_for_claude(inputs, [judge_writer])
    if not args.report_only:
        config = writer_config(judge_writer, 0.0, judge_schema("xai"), max_tokens=MAX_TOKENS)
        with OpenAICompatibleClient(config) as client:
            run(args.run_dir, judge_writer, client, todo)
    calls = current_calls(read_jsonl(args.run_dir / "judge_check" / CALLS)[0], todo, judge_writer.name,
                          judge_prompt_version("xai"))
    text = report(summarise(calls), layer1_agreement(judged_replies(args.run_dir, judge_writer)),
                  args.run_dir, judge_writer.name)
    (args.run_dir / "judge_check" / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
