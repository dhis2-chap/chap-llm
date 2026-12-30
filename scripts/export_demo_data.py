"""Export what the team demo shows into one JSON file: saved replies, facts, prompts and results.

    uv run python scripts/export_demo_data.py --out <path>/demo-data.json

Development only. Everything comes from the approved example inputs (evals/inputs.py) and
the saved eval runs (evals/runs/, gitignored), so nothing real goes into the file. The
replies hold the example's province names; keep the file out of git like the runs.

Per input and audience, for all three result types: the facts, the prompt, and one saved
reply per writer, checked again with today's code, with the judge's verdicts on its
statements. Evaluation: qwen2.5:3b and 14b (baseline v2), plus the forecast bands of one
location for the chart. XAI: 14b and 32b (the rerun with the new prompt), plus the LIME
weights. Signal: 14b (the last signal run). Also the eval results per writer and type.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for evals/

from chap_core.assessment.evaluation import Evaluation  # noqa: E402

from chap_llm.adapter.xai import load_xai  # noqa: E402
from chap_llm.check import check_reply  # noqa: E402
from chap_llm.contracts.audience import AUDIENCES  # noqa: E402
from chap_llm.prompt import build_prompt  # noqa: E402
from evals.inputs import INPUTS, RUNS  # noqa: E402
from evals.result_types import facts_for  # noqa: E402

# Per result type: the saved run, the writers whose replies are shown, and the inputs.
WRITERS = ("qwen2.5:3b", "qwen2.5:14b")  # evaluation (baseline v2)
V2_RUN = "2026-12-18_baseline_v2"
V1_RUNS = "2026-12-17_terms_and_ladder"  # 3B in compare_terms, 7B/14B/32B in ladder_*_terms
EVALUATION_INPUTS = ("laos_small", "lao_large", "lao_seasonal_median", "lao_simple_multistep")
XAI_RUN, XAI_WRITERS = "2026-12-29_xai_rerun_14b_32b", ("qwen2.5:14b", "qwen2.5:32b")
XAI_INPUTS = ("xai_minimalist", "xai_multistep", "xai_minimalist_undeclared_driver", "xai_multistep_vientiane_capital")
SIGNAL_RUN, SIGNAL_WRITERS = "2026-12-29_signal_v4_14b", ("qwen2.5:14b",)
SIGNAL_INPUTS = ("signal_clear", "signal_just", "signal_just_missed", "signal_clearly_none", "signal_lower_level", "signal_not_judged")
LABELS = {
    "laos_small": "Small Laos example (3 provinces, 2 splits)",
    "lao_large": "Naive model (16 provinces)",
    "lao_seasonal_median": "Seasonal median (16 provinces)",
    "lao_simple_multistep": "Simple multistep, rainfall and temperature (16 provinces)",
    "xai_minimalist": "Minimalist model (linear, rainfall and temperature), Bokeo",
    "xai_multistep": "Simple multistep (random forest), Bokeo",
    "xai_minimalist_undeclared_driver": "Minimalist model leaning on an input it does not declare, Bokeo",
    "xai_multistep_vientiane_capital": "Simple multistep, Vientiane Capital",
    "signal_clear": "Clearly raised: Khammouane, 2010-07",
    "signal_just": "Just raised: Champasak, 2009-04",
    "signal_just_missed": "Just missed: Bolikhamsai, 2009-05",
    "signal_clearly_none": "Clearly no signal: Champasak, 2009-08",
    "signal_lower_level": "Two levels, the lower one raised: Luang Prabang, 2010-04",
    "signal_not_judged": "Not judged (too little history): Savannakhet, 2010-01",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def pick_reply(rows: list[dict[str, Any]], name: str, audience: str, writer: str) -> dict[str, Any] | None:
    """The first saved reply that passed for this case, else the first one."""
    case = sorted((r for r in rows if (r["input"], r["audience"], r["writer"]) == (name, audience, writer)), key=lambda r: r["repeat"])
    passed = [r for r in case if r.get("status") == "ok"]
    return (passed or case or [None])[0]


def judged(judgements: list[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The judge's statements for this exact reply (same input, audience, writer, repeat)."""
    key = (record["input"], record["audience"], record["writer"], record["repeat"])
    for j in judgements:
        if (j["input"], j["audience"], j["writer"], j["repeat"]) == key and j.get("statements"):
            return [{k: s.get(k) for k in ("field", "statement", "verdict", "type", "fact", "explanation")} for s in j["statements"]]
    return None


def saved_reply(record: dict[str, Any], facts: dict[str, Any], judgements, result_type: str) -> dict[str, Any]:
    checked = check_reply(record["reply"], record["audience"], facts, result_type=result_type)
    return {
        "writer": record["writer"],
        "status": checked.status,  # checked again with today's code
        "explanation": checked.explanation.model_dump() if checked.explanation else None,
        "caveats": [c.model_dump() for c in checked.caveats],
        "problems": checked.problems,
        "failed_steps": checked.failed_steps,
        "raw_reply": record["reply"],  # shown in the pipeline view, also for a reply that failed
        "seconds": round(record["duration_ms"] / 1000, 1) if record.get("duration_ms") else None,
        "judge": judged(judgements, record),
    }


def forecast_bands(path: Path, location: str | None = None, horizon: int = 1) -> dict[str, Any]:
    """Observed cases and the forecast's 10/25/50/75/90th percentiles for one location, from the
    first forecast period of every split: the data for a band chart like chap-blocks' ResultPlot."""
    flat = Evaluation.from_file(path).to_flat()
    fc, obs = pd.DataFrame(flat.forecasts), pd.DataFrame(flat.observations)
    location = location or sorted(fc["location"].unique())[0]
    fc = fc[(fc["location"] == location) & (fc["horizon_distance"] == horizon)]
    q = fc.groupby("time_period")["forecast"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    observed = obs[obs["location"] == location].set_index("time_period")["disease_cases"]
    periods = [str(p) for p in q.index]
    return {
        "location": location, "horizon": horizon, "periods": periods,
        "observed": [None if pd.isna(observed.get(p)) else float(observed.get(p)) for p in q.index],
        **{name: [round(float(v), 1) for v in q[col]] for name, col in
           (("q10", 0.1), ("q25", 0.25), ("q50", 0.5), ("q75", 0.75), ("q90", 0.9))},
    }


def lime_weights(name: str) -> dict[str, Any]:
    item = INPUTS[name]
    result = load_xai(item.path, dataset=item.dataset)
    return {
        "model_name": result.model_name, "location": result.location, "horizon": result.horizon,
        "runs": [{"seed": run.seed, "r2": round(run.surrogate_r2, 3), "weights": [{"feature": w.feature, "input": w.input, "lag": w.lag, "coefficient": round(w.coefficient, 4)} for w in run.weights]} for run in result.runs],
    }


def results(report_dir: Path) -> dict[str, Any]:
    """Layer 1 pass rate and layer 2 errors per reply, per writer and audience, from a run's reports."""
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    layer1 = report_dir / "layer1_check.json"
    if layer1.exists():
        for row in json.loads(layer1.read_text())["rows"]:
            calls = row["n"] - row.get("error", 0)
            out[row["writer"]].setdefault(row["audience"], {})["pass_rate"] = round(row["ok"] / calls, 3) if calls else None
    for layer2 in report_dir.glob("layer2_judge_*.json"):
        data = json.loads(layer2.read_text())
        for row in data["rows"]:
            cell = out[row["writer"]].setdefault(row["audience"], {})
            cell["errors_per_reply"] = round(row["errors"] / row["judged"], 2) if row["judged"] else None
            cell["judge_prompt"] = data["meta"].get("judge_prompt")
    return out


def eval_results() -> dict[str, Any]:
    v1: dict[str, Any] = {}
    base = RUNS / V1_RUNS
    for folder in [base / "2026-12-17_compare_terms", *sorted(base.glob("2026-12-17_ladder_*_terms"))]:
        for writer, cells in results(folder / "reports").items():
            v1[writer] = cells
    return {
        "v2": {"label": "Evaluation, baseline v2 (18 Dec)", "writers": results(RUNS / V2_RUN / "reports")},
        "v1": {"label": "Evaluation, baseline v1 (17 Dec, older prompts and judge)", "writers": v1},
        "xai": {"label": "XAI, rerun with the new prompt (29 Dec)", "writers": results(RUNS / XAI_RUN / "reports")},
        "signal": {"label": "Signal, last 14B run (29 Dec)", "writers": results(RUNS / SIGNAL_RUN / "reports")},
    }


def entries(names, result_type: str, run: str, writers) -> dict[str, Any]:
    """Per input: label, and per audience the facts, the prompt and the saved replies of ``writers`` from ``run``."""
    rows, judgements = read_jsonl(RUNS / run / "replies.jsonl"), read_jsonl(RUNS / run / "judgements.jsonl")
    out: dict[str, Any] = {}
    for name in names:
        item, audiences = INPUTS[name], {}
        for audience in AUDIENCES:
            facts = facts_for(item, audience)
            system, user = build_prompt(facts, audience, result_type=result_type)
            replies = {}
            for writer in writers:
                record = pick_reply(rows, name, audience, writer)
                if record:
                    replies[writer] = saved_reply(record, facts, judgements, result_type)
            audiences[audience] = {"facts": facts, "prompt": {"system": system, "user": user}, "replies": replies}
        out[name] = {"label": LABELS[name], "audiences": audiences}
    return out


def main() -> None:
    global RUNS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", type=Path, default=None, help="the folder with the saved eval runs (default: evals/runs)")
    args = parser.parse_args()
    if args.runs is not None:
        RUNS = args.runs

    rows = read_jsonl(RUNS / V2_RUN / "replies.jsonl")
    judgements = read_jsonl(RUNS / V2_RUN / "judgements.jsonl")
    if not rows:
        sys.exit(f"No saved replies in {RUNS / V2_RUN}: run the baseline v2 eval first.")

    evaluation: dict[str, Any] = {}
    for name in EVALUATION_INPUTS:
        item, entry = INPUTS[name], {"label": LABELS[name], "audiences": {}}
        for audience in AUDIENCES:
            facts = facts_for(item, audience)
            system, user = build_prompt(facts, audience, result_type="evaluation")
            replies = {}
            for writer in WRITERS:
                record = pick_reply(rows, name, audience, writer)
                if record:
                    replies[writer] = saved_reply(record, facts, judgements, "evaluation")
            entry["audiences"][audience] = {"facts": facts, "prompt": {"system": system, "user": user}, "replies": replies}
        entry["chart"] = forecast_bands(item.path)
        evaluation[name] = entry

    xai = entries(XAI_INPUTS, "xai", XAI_RUN, XAI_WRITERS)
    for name in XAI_INPUTS:
        xai[name]["lime"] = lime_weights(name)
    signal = entries(SIGNAL_INPUTS, "signal", SIGNAL_RUN, SIGNAL_WRITERS)

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Approved example data only. Saved replies from the eval runs, checked again with today's code.",
        "writers": {"evaluation": list(WRITERS), "xai": list(XAI_WRITERS), "signal": list(SIGNAL_WRITERS)},
        "evaluation": evaluation,
        "xai": xai,
        "signal": signal,
        "eval_results": eval_results(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print(f"Wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
