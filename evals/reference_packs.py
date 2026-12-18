"""Packs for the reference group (CLIM-1881): one per example and audience.

A pack is what an expert needs to write a reference explanation: a reader card, the
facts the LLM gets (in readable form, with the rule behind each label), the sentences
code adds, and a form. Everything comes from the code the pipeline uses, so a pack
always matches what the LLM sees. The guidelines (evals/reference_group/GUIDELINES.md)
are written by hand.

Run: uv run python -m evals.reference_packs
The packs are local only (evals/reference_group/ is gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.contracts.audience import AUDIENCES
from chap_llm.contracts.evaluation import EvaluationResult
from chap_llm.facts import _thresholds as t
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.caveats import build_caveats
from chap_llm.llm.example_data import is_approved_example
from chap_llm.prompt import (
    evaluation_decision_maker,
    evaluation_district_health_officer,
    evaluation_epidemiologist,
)
from chap_llm.prompt._shared import OUTPUT_SCHEMA_HEADER
from evals.edge_cases import make_edge_cases
from evals.inputs import APPROVED_LIST, INPUTS

PACKS = Path(__file__).resolve().parent / "reference_group" / "packs"

PROMPTS = {
    "epidemiologist": evaluation_epidemiologist.SYSTEM_PROMPT,
    "district_health_officer": evaluation_district_health_officer.SYSTEM_PROMPT,
    "decision_maker": evaluation_decision_maker.SYSTEM_PROMPT,
}

# Who reads the explanation, written from each audience's prompt.
READERS = {
    "epidemiologist": {
        "who": "An epidemiologist. Technical: knows CRPS, calibration, the 80% and 50% bands, "
               "sensitivity and specificity.",
        "question": "How good is the model, by each metric, and where is the evidence thin?",
        "gets": "All metric numbers and labels, how often the 80% and 50% bands held the reported "
                "value, results per horizon and per location, outbreak counts and the signal policy.",
        "not": "Nothing is held back.",
    },
    "district_health_officer": {
        "who": "A district health officer. Not a statistician. Uses the model's signals to "
               "decide when to act.",
        "question": "How far can the signals be trusted, and what do they mean?",
        "gets": "Outbreak counts (caught, missed, false alarms), sensitivity and specificity as "
                "decimals, the signal policy, plain-word accuracy and bias.",
        "not": "CRPS, MAE, the bands and other technical metric names. Rates are given as counts or "
               "as the decimals in the facts, never as percentages: write \"signals were raised for "
               "4 of 6 outbreaks\", not \"67%\".",
    },
    "decision_maker": {
        "who": "A decision maker who allocates resources at national level. Little time, no "
               "technical background.",
        "question": "How reliable is this model, what does it do well, and what does it not know?",
        "gets": "Labels only: accuracy, bias, outbreak detection, and how outbreaks were defined.",
        "not": "Counts, metric numbers and technical metric names. Code adds the sentence on how "
               "outbreaks were defined.",
    },
}

UNJUDGED = {"unknown", "too_few_outbreaks", "too_few_non_outbreaks"}

MEANINGS = {
    "low_error": "Forecast error is small compared with the range of reported cases",
    "moderate_error": "Forecast error is moderate compared with the range of reported cases",
    "high_error": "Forecast error is large compared with the range of reported cases",
    "unbiased": "Forecasts are not clearly too high or too low",
    "overestimates": "Forecasts tend to be above what happened",
    "underestimates": "Forecasts tend to be below what happened",
    "well_calibrated": "The band held the reported value about as often as intended",
    "intervals_too_narrow": "The band missed the reported value too often: the model is overconfident",
    "intervals_too_wide": "The band held the reported value more often than intended: the model is underconfident",
    "degrades_with_horizon": "Forecasts further ahead are clearly worse",
    "stable": "No clear difference between near and far forecasts",
    "unknown": "This cannot be judged: it could not be computed from the data",
}

# Why a rate cannot be judged (as the facts glossary tells the LLM).
UNJUDGED_RATES = {
    ("Sensitivity", "unknown"): "This cannot be judged: no outbreaks in the test period",
    ("Sensitivity", "too_few_outbreaks"): "This cannot be judged: fewer than {} outbreaks",
    ("Specificity", "unknown"): "This cannot be judged: no places and periods without an outbreak in the test period",
    ("Specificity", "too_few_non_outbreaks"): "This cannot be judged: fewer than {} places and periods without an outbreak",
}

EXAMPLE_DATA = "Public example data, not real surveillance results."
EDGE_CASE_BASE = "lao_large"  # the example the edge cases are made from (evals/edge_cases.py)


def render_pack(example: str, audience: str, result: EvaluationResult, *, source: str) -> str:
    """The pack for one example and audience. ``source`` says where the data comes from.

    The version is a hash of everything below the header (facts, rules, meanings, the
    sentences code adds and the form), so it changes when anything the expert judged
    changes, also a rule that flips no label. A reference records it.
    """
    body = _body(build_evaluation_facts(result, audience), audience)
    version = hashlib.sha256(body.encode()).hexdigest()[:8]
    header = [
        f"# Pack: {example}, {_spaced(audience)}",
        "",
        f"Version `{version}`. Generated by `evals/reference_packs.py`. {source} "
        "Fill in only the reference form.",
        "",
    ]
    return "\n".join(header) + "\n" + body


def _body(facts: dict[str, Any], audience: str) -> str:
    reader = READERS[audience]
    lines = [
        "## Reader card",
        "",
        f"**Who**: {reader['who']}",
        "",
        f"**Their question**: {reader['question']}",
        "",
        f"**Gets**: {reader['gets']}",
        "",
        f"**Does not get**: {reader['not']}",
        "",
        "## Facts sheet",
        "",
        _what_was_evaluated(facts),
        "",
    ]
    lines += _accuracy_rows(facts)
    if audience == "epidemiologist":
        lines += _coverage_rows(facts) + _horizon_rows(facts) + _location_rows(facts)
    lines += _outbreak_rows(facts) + _policy_rows(facts)
    lines += _added_by_code(facts, audience) + _form(facts, audience)
    return "\n".join(lines) + "\n"


def _spaced(code: str) -> str:
    return code.replace("_", " ")


def _label(code: str) -> str:
    """A code as an expert reads it. A status that could not be judged says so."""
    return f"{_spaced(code)}, cannot be judged" if code in UNJUDGED else _spaced(code)


def _value(value: Any) -> str:
    return "not known" if value is None else str(value)


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return out + [""]


def _what_was_evaluated(facts: dict[str, Any]) -> str:
    m = facts["metadata"]
    return (
        f"What was evaluated: configured model `{m['model_name']}` (version {_value(m['model_version'])}), "
        f"{m['n_locations']} locations, {m['n_splits']} splits (points in the past the model forecasts from), forecasts up to "
        f"{m['max_horizon']} period{'' if m['max_horizon'] == 1 else 's'} ahead."
    )


# ── Rules: built from the thresholds, so they change when the rules change ──────


def _error_rule() -> str:
    return (f"Error divided by the range of reported values: below {t.CRPS_NORM_LOW_ERROR} = low, "
            f"below {t.CRPS_NORM_MODERATE_ERROR} = moderate, else high")


def _bias_rule() -> str:
    low, high = round(0.5 - t.BIAS_TOLERANCE, 3), round(0.5 + t.BIAS_TOLERANCE, 3)
    return (f"Share of forecasts above the reported value: {low} to {high} = unbiased, "
            "below = underestimates, above = overestimates")


def _coverage_rule(nominal: float) -> str:
    return (f"Within {t.COVERAGE_TOLERANCE} of {nominal} = well calibrated, below = too narrow, "
            "above = too wide")


def _rate_rule(high: float, moderate: float, minimum: int, events: str) -> str:
    return f"At least {high} = high, at least {moderate} = moderate, else low. Needs at least {minimum} {events}"


def _trend_rule() -> str:
    return (f"Error at the longest horizon at least {t.HORIZON_DEGRADATION_RATIO} times the error "
            "at the shortest = degrades, else stable")


# ── Facts sheet sections ──────────────────────────────────────────────────────


def _with_percent(facts: dict[str, Any], key: str) -> str:
    """A share, with the percentage the facts give for it (the epidemiologist's facts only)."""
    percent = facts.get(f"{key}_percent")
    return _value(facts[key]) + (f" = {percent}%" if percent is not None else "")


def _with_number(code: str, facts: dict[str, Any], key: str) -> str:
    """The label, with its number when this audience's facts have one (also a missing one)."""
    return f"{_label(code)} ({_with_percent(facts, key)})" if key in facts else _label(code)


def _accuracy_rows(facts: dict[str, Any]) -> list[str]:
    accuracy, calibration = facts["accuracy"], facts["calibration"]
    error, bias = accuracy["error_level"], calibration["bias"]
    rows = [
        ["Error level", _with_number(error, accuracy, "crps_norm"), MEANINGS[error], _error_rule()],
        ["Bias", _with_number(bias, calibration, "ratio_above_truth"), MEANINGS[bias], _bias_rule()],
    ]
    if "crps" in accuracy:
        rows += [
            ["CRPS", _value(accuracy["crps"]), "Average forecast error, in cases, taking the whole forecast spread into account", ""],
            ["MAE", _value(accuracy["mae"]), "Average absolute forecast error, in cases", ""],
        ]
    return ["### Accuracy", ""] + _table(["Fact", "Value", "What it means", "Rule behind the label"], rows)


def _coverage_rows(facts: dict[str, Any]) -> list[str]:
    c = facts["interval_coverage"]
    rows = []
    for name, key in (("80% band (10th to 90th percentile)", "coverage_10_90"),
                      ("50% band (25th to 75th percentile)", "coverage_25_75")):
        label, nominal = c[f"{key}_class"], c[f"{key}_nominal"]
        value = f"{_label(label)} (held {_with_percent(c, key)}, intended {_with_percent(c, f'{key}_nominal')})"
        rows.append([name, value, MEANINGS[label], _coverage_rule(nominal)])
    return ["### Calibration: how often the bands held the reported value", ""] + _table(["Fact", "Value", "What it means", "Rule behind the label"], rows)


def _horizon_rows(facts: dict[str, Any]) -> list[str]:
    h = facts["horizons"]
    trend = [["Trend", _label(h["trend"]), MEANINGS[h["trend"]], _trend_rule()]]
    per_horizon = [
        [row["horizon_distance"], row["n_evaluated"], _value(row["crps"]), _value(row["mae"]), _label(row["bias"])]
        for row in h["by_horizon"]
    ]
    return (["### Forecast horizon", ""]
            + _table(["Fact", "Value", "What it means", "Rule behind the label"], trend)
            + _table(["Periods ahead", "Checked", "CRPS", "MAE", "Bias"], per_horizon))


def _location_rows(facts: dict[str, Any]) -> list[str]:
    rows = [
        [loc["location"], loc["n_evaluated"], _value(loc["crps"]), _value(loc["mae"]),
         _label(loc["bias"]), _label(loc["coverage_10_90_class"])]
        for loc in facts["locations"]
    ]
    return ["### Locations", ""] + _table(["Location", "Checked", "CRPS", "MAE", "Bias", "80% band"], rows)


def _outbreak_rows(facts: dict[str, Any]) -> list[str]:
    o = facts["outbreak_detection"]
    rows = []
    if "counts" in o:
        c = o["counts"]
        rows += [
            ["Outbreaks", o["n_outbreaks"],
             "Places and periods where the reported cases went above the outbreak threshold", ""],
            ["Without an outbreak", o["n_non_outbreaks"], "Places and periods without an outbreak", ""],
            ["Signals raised", o["n_alerts"], "", ""],
            ["Caught (outbreak with a signal)", c["tp"], "", ""],
            ["Missed outbreaks (no signal)", c["fn"], "", ""],
            ["False alarms (signal, no outbreak)", c["fp"], "", ""],
            ["No outbreak, no signal", c["tn"], "", ""],
        ]
        rows.append(["Places and periods checked", o["n_evaluated"], "", ""])
    counts = "counts" in o
    rows += [
        _rate_row(o, "Sensitivity", "sensitivity", t.MIN_OUTBREAKS_TO_JUDGE,
                  "Share of outbreaks that a signal was raised for"
                  + (f" ({o['counts']['tp']} of {o['n_outbreaks']})" if counts else ""),
                  _rate_rule(t.SENSITIVITY_HIGH, t.SENSITIVITY_MODERATE, t.MIN_OUTBREAKS_TO_JUDGE, "outbreaks")),
        _rate_row(o, "Specificity", "specificity", t.MIN_NON_OUTBREAKS_TO_JUDGE,
                  "Of the places and periods without an outbreak, the share that no signal was raised for"
                  + (f" ({o['counts']['tn']} of {o['n_non_outbreaks']})" if counts else ""),
                  _rate_rule(t.SPECIFICITY_HIGH, t.SPECIFICITY_MODERATE, t.MIN_NON_OUTBREAKS_TO_JUDGE,
                             "places and periods without an outbreak")),
    ]
    return ["### Outbreak detection", ""] + _table(["Fact", "Value", "What it means", "Rule behind the label"], rows)


def _rate_row(o: dict[str, Any], name: str, key: str, minimum: int, meaning: str, rule: str) -> list[str]:
    """Sensitivity or specificity. The rate is shown only to audiences whose facts have it."""
    status = o[f"{key}_status"]
    value = _with_number(status, o, key)
    if status in UNJUDGED:
        meaning = UNJUDGED_RATES[(name, status)].format(minimum)
    return [name, value, meaning, rule]


def _policy_rows(facts: dict[str, Any]) -> list[str]:
    p = facts["outbreak_detection"]["alert_policy"]
    rows = [
        ["Strategy", _spaced(p["strategy"]), "How the outbreak threshold is worked out from cases reported earlier"],
        ["Past years used (baseline years)",
         f"{_value(p['baseline_years_used'])} of {_value(p['baseline_years_requested'])} requested",
         "The past years the outbreak threshold is worked out from. Not related to a baseline model"],
    ]
    if "quantile" in p:
        rows += [
            ["Quantile", _value(p["quantile"]), "The outbreak threshold sits above this share of past values"],
            ["Chance (exceedance threshold)", _value(p["exceedance_threshold"]),
             "A signal is raised when the forecast gives at least this chance that the cases go above "
             "the outbreak threshold"],
            ["Source", _spaced(p["source"]), ""],
        ]
    return ["### Signal policy", ""] + _table(["Fact", "Value", "What it means"], rows)


def _added_by_code(facts: dict[str, Any], audience: str) -> list[str]:
    caveats = build_caveats(facts["caveats"], audience, facts["outbreak_detection"]["alert_policy"])
    return (["## Added by code (do not write these, but check them in part D)", ""]
            + [f"- {caveat.text}" for caveat in caveats] + [""])


# ── The form ──────────────────────────────────────────────────────────────────


def _output_format(audience: str) -> dict[str, Any]:
    """The JSON format the LLM must return, read from the audience's prompt."""
    prompt = PROMPTS[audience]
    start = prompt.index("{", prompt.index(OUTPUT_SCHEMA_HEADER))
    return json.JSONDecoder().raw_decode(prompt, start)[0]


def _feedback_labels(facts: dict[str, Any]) -> list[tuple[str, str]]:
    o = facts["outbreak_detection"]
    labels = [
        ("Error level", facts["accuracy"]["error_level"]),
        ("Bias", facts["calibration"]["bias"]),
        ("Sensitivity", o["sensitivity_status"]),
        ("Specificity", o["specificity_status"]),
    ]
    if "interval_coverage" in facts:
        c = facts["interval_coverage"]
        labels += [
            ("80% band", c["coverage_10_90_class"]),
            ("50% band", c["coverage_25_75_class"]),
            ("Horizon trend", facts["horizons"]["trend"]),
        ]
    return labels


def _form(facts: dict[str, Any], audience: str) -> list[str]:
    output = _output_format(audience)
    lines = [
        "## Reference form",
        "",
        "### A. Key points",
        "",
    ]
    lines += _table(["#", "Point", "must / should", "From which fact"], [[n, "", "", ""] for n in (1, 2, 3)])
    lines += ["### B. Must not say", "", "-", "", "### C. Model answer", ""]
    if output["sections"]:
        lines += ["Use exactly this format: a summary of one or two sentences, then these sections.", ""]
    else:
        lines += ["Use exactly this format: a summary of at most two sentences, and nothing else.", ""]
    lines += [f"**Summary** ({output['summary']}):", ""]
    for section in output["sections"]:
        lines += [f"**{section['heading']}** ({section['body']}):", ""]
    lines += ["### D. Feedback on the facts", ""]
    lines += _table(["Label", "Agree?", "If not, what should it be, and why?"],
                    [[f"{name}: {_label(code)}", "", ""] for name, code in _feedback_labels(facts)])
    lines += ["Sentences added by code: correct and clear for this reader?", "", "Missing facts:"]
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=PACKS, help="folder for the packs (default: %(default)s)")
    args = parser.parse_args(argv)
    # The packs go to the reference group and say they hold example data: check that first.
    for example, path in INPUTS.items():
        if not is_approved_example(path, APPROVED_LIST):
            sys.exit(f"STOPPED: nothing was written. Input '{example}' is not on the approved "
                     f"example list ({APPROVED_LIST.name}).")
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("pack_*.md"):  # a renamed or removed case must not leave a stale pack
        old.unlink()
    results ={example: load_evaluation(path) for example, path in INPUTS.items()}
    packs = [(example, result, EXAMPLE_DATA) for example, result in results.items()]
    for case, (shows, result) in make_edge_cases(results[EDGE_CASE_BASE]).items():
        source = f"Lao example data, changed by hand to show: {shows}. Not real surveillance results."
        packs.append((f"edge_{case}", result, source))
    for name, result, source in packs:
        for audience in AUDIENCES:
            path = args.out / f"pack_{name}_{audience}.md"
            path.write_text(render_pack(name, audience, result, source=source))
            print(path)


if __name__ == "__main__":
    main()
