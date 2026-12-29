"""What the eval harness needs to know per result type (evaluation, xai, signal).

The run, check, judge, report and resume code is the same for every result type. What
differs is here: how an input becomes facts, which files an input reads (for the
approved list and the input hash), and what the LLM judge looks for (the fact glossary,
the error types and an example fact path). A new result type adds one entry to
RESULT_TYPES and its inputs to evals/inputs.py. The pipeline already takes the result
type (build_prompt, check_reply, explanation_json_schema).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Callable, Optional

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.adapter.signal import load_signal
from chap_llm.adapter.xai import load_xai
from chap_llm.contracts.signal import SignalResult
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.signal import build_signal_facts
from chap_llm.facts.xai import build_xai_facts
from chap_llm.llm.example_data import file_sha256
from chap_llm.prompt.evaluation import shared as evaluation_prompt
from chap_llm.prompt.signal import shared as signal_prompt
from chap_llm.prompt.signal.epidemiologist import epidemiologist_glossary
from chap_llm.prompt.xai import shared as xai_prompt
from evals.signal_policies import POLICIES, policy_version


@dataclass(frozen=True)
class Input:
    """One input the harness runs on.

    evaluation: ``path`` is an eval.nc file. xai: ``path`` is a folder of ``seed_<n>.json``
    files, ``dataset`` the CSV the LIME run used, and ``seeds`` the seeds to read (None =
    every seed file in the folder; a subset makes an edge case from the same real files).
    ``features_used_by_model``: the inputs the model declares it uses, passed to
    ``load_xai`` (the seed files cannot say this); None = not known, as in production today.
    ``target``: the column the model forecasts, for seed files that do not record it (the
    contract needs it with a declared list); None = read it from the seed files.
    signal: ``path`` is an eval.nc file, ``cell`` the forecast to explain (place, period as in
    the contract, horizon) and ``policy`` the signal policy (evals/signal_policies.py).
    """

    result_type: str
    path: Path
    dataset: Optional[Path] = None
    seeds: Optional[tuple[int, ...]] = None
    features_used_by_model: Optional[tuple[str, ...]] = None
    target: Optional[str] = None
    cell: Optional[tuple[str, str, int]] = None
    policy: Optional[str] = None

    def files(self) -> list[Path]:
        """Every file the input reads. Each must be on the approved list before Claude
        sees anything made from it."""
        if not self.path.is_dir():  # a file (a missing one fails when it is read)
            return [self.path]
        if self.seeds is None:
            seed_files = sorted(self.path.glob("seed_*.json"))
        else:
            seed_files = [self.path / f"seed_{seed}.json" for seed in self.seeds]
        return [*seed_files, *([self.dataset] if self.dataset else [])]

    def sha256(self) -> str:
        """One file: its SHA-256, as before (so earlier runs still match). Several files:
        the SHA-256 of their names and hashes, so a change to any of them is a new version.
        A declared input list, a target, a forecast and a signal policy are part of the version
        too: the same files with another one give other facts."""
        files = self.files()
        extra = (self.features_used_by_model, self.target, self.cell, self.policy)
        if len(files) == 1 and all(value is None for value in extra):
            return file_sha256(files[0])
        listing = "".join(f"{path.name} {file_sha256(path)}\n" for path in files)
        if self.features_used_by_model is not None:
            listing += f"features_used_by_model {sorted(self.features_used_by_model)}\n"
        if self.target is not None:
            listing += f"target {self.target}\n"
        if self.cell is not None:
            listing += f"cell {self.cell}\n"
        if self.policy is not None:
            listing += f"policy {policy_version(self.policy)}"
        return hashlib.sha256(listing.encode()).hexdigest()


def as_input(value: Input | Path) -> Input:
    """A bare path is an evaluation file (how the harness took inputs before XAI)."""
    return value if isinstance(value, Input) else Input("evaluation", Path(value))


@dataclass(frozen=True)
class ResultType:
    """What the harness needs for one result type."""

    build_facts: Callable[[Input, str], dict[str, Any]]  # input, audience -> facts
    subject: str  # completes "You check an explanation of ..." in the judge prompt
    fact_glossary: str  # how to read the facts, from the prompt layer
    error_types: tuple[str, ...]  # the judge's types, ending with "other"
    error_type_rules: str  # one rule per type, for the judge prompt
    fact_example: str  # an example fact path, for the judge prompt
    # facts -> glossary, when only part of ``fact_glossary`` applies to one input. Then
    # ``fact_glossary`` holds every part: it is for the prompt version, not for the judge.
    case_glossary: Optional[Callable[[dict[str, Any]], str]] = None


def _evaluation_facts(item: Input, audience: str) -> dict[str, Any]:
    return build_evaluation_facts(load_evaluation(item.path), audience)


def _xai_facts(item: Input, audience: str) -> dict[str, Any]:
    seeds = list(item.seeds) if item.seeds is not None else None
    declared = list(item.features_used_by_model) if item.features_used_by_model is not None else None
    target = {} if item.target is None else {"target": item.target}
    result = load_xai(item.path, seeds=seeds, dataset=item.dataset, features_used_by_model=declared, **target)
    return build_xai_facts(result, audience)


@cache
def _signal(item: Input) -> SignalResult:
    if item.cell is None or item.policy is None:
        raise ValueError("A signal input needs a cell and a policy.")
    # the policy's name is not passed on: it is not in the facts, so it would change nothing
    return load_signal(item.path, *item.cell, levels=POLICIES[item.policy])


def _signal_facts(item: Input, audience: str) -> dict[str, Any]:
    return build_signal_facts(_signal(item), audience)


# What the writer's rules explain and the glossary does not, so the judge does not call it unsupported.
_SIGNAL_METHODS = """\
- threshold_rule.strategy: the method. percentile and seasonal use the cases reported at the same
  time of year in past years (seasonal takes their average); c_sum takes the average of the cases
  at the same time of year and just before and after it.
"""
_SIGNAL_ALL_YEARS = """\
- threshold_rule.baseline_years_requested is null: the method uses all the years of past data
  there are, and no number of years was requested.
"""
_SIGNAL_ALL_USABLE_YEARS = """\
- threshold_rule.baseline_years_used is lower than baseline_years_requested, but no past data is
  missing: at this time of year the method cannot use every year that was requested.
"""
_SIGNAL_RESULT = """\
- percent is the share of the model's forecast samples above the outbreak threshold, so 100 means
  all of them and 0 none of them.
- margin just_reached and just_below mean that the result is uncertain. clearly_reached and
  clearly_below mean that the chance was clearly above or below the chance needed.
"""


def _signal_glossary(case: signal_prompt.Case, audience: str = "epidemiologist") -> str:
    """The parts of the writer's glossary for this case, and what the judge needs beside them."""
    parts = [signal_prompt.fact_glossary(case)]
    if audience == "epidemiologist":  # only these facts have the levels and the method's setting
        parts.append(epidemiologist_glossary(case))
    parts += [
        _SIGNAL_METHODS,
        case.text("all_years", _SIGNAL_ALL_YEARS),
        case.text("all_usable_years", _SIGNAL_ALL_USABLE_YEARS),
        case.text("judged", _SIGNAL_RESULT),
    ]
    return "\n".join(part.rstrip("\n") for part in parts if part) + "\n"


RESULT_TYPES: dict[str, ResultType] = {
    "evaluation": ResultType(
        build_facts=_evaluation_facts,
        subject="a disease-forecast evaluation",
        fact_glossary=evaluation_prompt.FACT_GLOSSARY,
        error_types=("status", "direction", "reason", "unsupported", "judged_unknown", "overgeneralised", "other"),
        error_type_rules="""\
  "status": a status or level that differs from the facts (for example "low" when the facts say high),
  "direction": the wrong direction (for example over- instead of underestimates),
  "reason": a wrong cause or explanation for a fact,
  "unsupported": a claim the facts do not back up,
  "judged_unknown": says something could not be judged when the facts judge it,
  "overgeneralised": true for a part but said of the whole (for example "the intervals are
    miscalibrated" when only one of the two intervals is),
  "other": any other kind of problem; then describe the kind of problem in a few words.
""",
        fact_example="outbreak_detection.sensitivity_status",
    ),
    "xai": ResultType(
        build_facts=_xai_facts,
        subject="what one disease forecast relied on (a LIME explanation)",
        fact_glossary=xai_prompt.FACT_GLOSSARY + "\n" + xai_prompt.EPIDEMIOLOGIST_GLOSSARY,
        error_types=("causal", "driver", "direction", "size", "certainty", "unsupported", "other"),
        error_type_rules="""\
  "causal": says an input causes outbreaks or cases, when the facts only say what the model relied on,
  "driver": calls an input a main driver, or the largest one, when the facts do not,
  "direction": the wrong direction for an input (for example up when the facts say down), or a
    direction for an input the facts call not reliable,
  "size": states or compares the size of an input's effect in a way the facts do not give,
  "certainty": more or less trust than the facts give (for example "the explanation is reliable"
    when the fit is weak, or a main driver called doubtful),
  "unsupported": a claim the facts do not back up,
  "other": any other kind of problem; then describe the kind of problem in a few words.
""",
        fact_example="main_drivers.0.direction",
    ),
    "signal": ResultType(
        build_facts=_signal_facts,
        subject="whether one disease forecast raised a signal",
        fact_glossary=_signal_glossary(signal_prompt.ALL_PARTS),
        case_glossary=lambda facts: _signal_glossary(signal_prompt.case_of(facts), facts["audience"]),
        error_types=(
            "outcome", "level", "chance", "closeness", "certainty", "threshold_rule", "cause_or_advice", "unsupported",
            "other"),
        error_type_rules="""\
  "outcome": the wrong outcome (a signal, no signal, or could not be judged),
  "level": the wrong level of the signal policy, or the result of one level given to another,
  "chance": says the chance is of something else than cases above the outbreak threshold, or
    swaps the chance the model gives and the chance needed,
  "closeness": the wrong margin (for example "clearly" when the facts say just_reached, or an
    uncertain result when the facts say clearly_reached),
  "certainty": an outbreak stated as certain, confirmed or expected, or a place called safe
    because there was no signal,
  "threshold_rule": the wrong method or setting for the outbreak threshold, or a wrong claim
    about the past data behind it,
  "cause_or_advice": says why the chance is high or low, or what someone should do,
  "unsupported": another claim the facts do not back up,
  "other": any other kind of problem; then describe the kind of problem in a few words.
""",
        fact_example="chance.margin",
    ),
}


def result_type_of(record: dict[str, Any]) -> str:
    """The result type of a reply or judgement record. Records from before XAI have none:
    they are evaluation."""
    return record.get("result_type") or "evaluation"


@cache
def facts_for(item: Input, audience: str) -> dict[str, Any]:
    return RESULT_TYPES[item.result_type].build_facts(item, audience)
