"""Adapter: reads the per-seed LIME results for one forecast and returns a LimeResult contract.

LIME takes minutes per forecast, so chap-llm never runs it during a request. An offline run
(``scripts/run_lime.py``) calls chap-core's ``explain()`` once per seed and writes one
``seed_<n>.json`` per seed into a folder. ``load_xai(folder)`` reads them.

Each seed file holds: ``model``, ``location``, ``horizon``, ``seed``, ``params`` (the LIME
settings, as ``explain()`` names them), ``seconds``, ``metrics`` (``r2``, ``n_eff`` and the
faithfulness metrics) and ``coefficients`` (``[name, coefficient]`` pairs). Files written by
``scripts/run_lime.py`` also hold ``model_name``, ``model_version``, ``csv``,
``segment_periods``, ``history`` (the explained history's first and last period and length),
``training_id`` (one per trained model) and what the model template declares; the 2026-12-21 spike files lack
some of these, so every extra key is optional.

Imports only from chap_core: the feature-name parser and the segmenter are chap-core's own.
"""

from __future__ import annotations

import json
import logging
import math
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from chap_core.explainability.plot import parse_coefficients
from chap_core.explainability.segment import UniformSegmentation
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

from chap_llm.contracts.xai import FeatureWeight, LimeResult, LimeRun, LimeSettings, SegmentSpan

logger = logging.getLogger(__name__)

# the keys every seed of one forecast must agree on. training_id: every seed must explain the
# same trained model (a resumed run retrains, and a random model then differs).
_SHARED_KEYS = (
    "model", "model_name", "model_version", "csv", "location", "horizon", "params", "segment_periods",
    "history", "training_id",
)

# explain()'s parameter names -> LimeSettings fields
_SETTING_NAMES = {
    "granularity": "granularity",
    "num_perturbations": "num_perturbations",
    "surrogate_name": "surrogate",
    "segmenter_name": "segmenter",
    "sampler_name": "sampler",
    "weighter_name": "weighter",
}


class FromSeedFiles(Enum):
    """load_xai's default for ``target``: read it from the seed files (None means "no target")."""

    TARGET = "the seed files' model_declares.target"


FROM_SEED_FILES = FromSeedFiles.TARGET


def load_xai(
    results_dir: str | Path,
    *,
    seeds: Optional[list[int]] = None,
    dataset: Optional[DataSet | str | Path] = None,
    model_name: Optional[str] = None,
    model_version: Optional[str] = None,
    training_data: Optional[str] = None,
    features_used_by_model: Optional[list[str]] = None,
    target: Optional[str] | FromSeedFiles = FROM_SEED_FILES,
) -> LimeResult:
    """Read the ``seed_<n>.json`` files in ``results_dir`` (one forecast) into a LimeResult.

    Args:
        results_dir: the folder with one ``seed_<n>.json`` per seed, all for the same model,
            location, horizon and LIME settings.
        seeds: the seeds that must be there. None reads every ``seed_*.json`` in the folder.
        dataset: the data the run used (a chap DataSet or the path of its CSV). Used only to
            turn segment indices into time periods when the seed files do not already hold
            ``segment_periods``. When the files record the run's ``history`` (first and last
            period, length), the dataset must match it; older files cannot be checked, which
            is logged. None: segment periods stay None unless the files hold them.
        model_name: overrides the files' ``model_name`` / ``model``. Needed when the files
            only hold a service address (a chapkit model), which must not reach the LLM.
        model_version: overrides the files' ``model_version``.
        training_data: what the model was trained on. Default: the files' ``csv`` file name.
        features_used_by_model: the inputs the model declares it uses, if the caller knows
            them. The seed files cannot say this reliably (see ``scripts/run_lime.py``).
        target: the column the model forecasts. Default: the files' ``model_declares.target``
            (written by ``scripts/run_lime.py``), else None; a files' target that is not an
            input of the explanation is treated as None, with a warning (chap-core's LIME
            explains ``disease_cases``, whatever the template's target). Pass None for no
            target. The facts layer uses it to tell the model's own case history apart from
            other inputs.

    Raises:
        FileNotFoundError: the folder, or a requested seed file, is missing.
        ValueError: the files disagree on the forecast, settings or trained model, a file
            lacks a required key, the dataset does not match the run's history, or the model
            name is a URL. The contract's own checks also raise ValueError.
    """
    records = _read_records(Path(results_dir), seeds)
    shared = _shared(records)

    settings = _settings(shared["params"])
    runs = [_run(record) for record in records]

    name = model_name or shared.get("model_name") or shared.get("model")
    if not name:
        raise ValueError("The seed files name no model; pass model_name.")
    if "://" in name:
        raise ValueError(
            f"The model name {name!r} is an address, not a name (a chapkit service). Pass model_name, "
            "for example the model's Model Marketplace id."
        )

    lag_inputs = sorted({w.input for w in runs[0].weights if w.lag is not None})
    periods = _stored_segment_periods(shared.get("segment_periods"))
    if periods is None and lag_inputs and dataset is not None:
        periods = segment_periods(
            dataset, shared["location"], lag_inputs, settings, last_n=shared["params"].get("last_n"),
            expected_history=shared.get("history"),
        )

    return LimeResult(
        model_name=name,
        model_version=model_version or shared.get("model_version"),
        training_data=training_data or shared.get("csv"),
        location=shared["location"],
        horizon=shared["horizon"],
        settings=settings,
        runs=runs,
        features_used_by_model=features_used_by_model,
        target=_target(records, target, {w.input for w in runs[0].weights}),
        segment_periods=periods if lag_inputs else None,
    )


def segment_periods(
    dataset: DataSet | str | Path,
    location: str,
    inputs: list[str],
    settings: LimeSettings,
    *,
    last_n: Optional[int] = None,
    expected_history: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, list[SegmentSpan]]]:
    """The first and last time period of each history segment, for each input in ``inputs``.

    chap-core's ``explain()`` segments each input's history at ``location`` (its rows in time
    order, the last ``last_n`` when given) and keeps the row spans per lag. This runs the same
    chap-core segmenter on the same rows and maps the spans to chap time periods.

    Only the ``uniform`` segmenter is supported: it cuts by length alone, so the spans are the
    same for every input. The other segmenters cut by the values, after chap-core's own
    preparation (missing values filled, a window size it derives); repeating that here would
    reimplement chap-core, so they return None (the facts then cannot say how recent a
    segment is).

    ``expected_history`` (``first_period``, ``last_period``, ``n_periods``, as the run script
    records it) guards against a different or updated dataset: it must match, or this raises.
    Without it the dataset cannot be checked, which is logged.
    """
    if settings.segmenter != "uniform":
        logger.info("Segment periods are left unknown: segmenter %r is not supported.", settings.segmenter)
        return None
    if not isinstance(dataset, DataSet):
        dataset = DataSet.from_csv(dataset)
    periods = _explained_periods(dataset, location, last_n)
    found = explained_history(dataset, location, last_n)
    if expected_history is None:
        logger.warning("Segment periods for %r computed from a dataset the seed files cannot confirm.", location)
    elif found != expected_history:
        raise ValueError(f"The dataset does not match the run's history at {location!r}: run {expected_history}, dataset {found}.")
    _, indices = UniformSegmentation(num_segments=settings.granularity).segment(pd.Series(periods))
    spans = [
        SegmentSpan(lag=lag, first_period=periods[start], last_period=periods[end - 1])
        for lag, (start, end) in sorted(indices.items())
    ]
    return {name: list(spans) for name in inputs}


def explained_history(dataset: DataSet, location: str, last_n: Optional[int] = None) -> dict[str, Any]:
    """The history ``explain()`` segments at ``location``: its first and last period and its
    length, after ``last_n``. The run script stores it; ``segment_periods`` checks against it."""
    periods = _explained_periods(dataset, location, last_n)
    return {"first_period": periods[0], "last_period": periods[-1], "n_periods": len(periods)}


# ── helpers ────────────────────────────────────────────────────────────────────

def _target(records: list[dict[str, Any]], given: Optional[str] | FromSeedFiles, inputs: set[str]) -> Optional[str]:
    """The caller's target, or the seed files' one. A given target must match the files';
    None (no target) does not read the files' target at all.

    The files' target is dropped (None: not known) when it names no input of the
    explanation: chap-core's LIME always explains the history of the ``disease_cases``
    column, so a template whose target is another column ("incidence") has no input for it.
    A target the caller gives is not dropped: the contract rejects a wrong name. It must
    match the files' target, unless that one names no input."""
    if given is None:
        return None
    declared = _declared_target(records)
    files_target_unusable = declared is not None and declared not in inputs
    if given is FROM_SEED_FILES:
        if files_target_unusable:
            logger.warning("The seed files' target %r is not an input of the explanation %s; "
                           "it is treated as not known.", declared, sorted(inputs))
            return None
        return declared
    # a files' target that names no input cannot be compared with: the caller's one is used
    # (the contract still checks that it is an input)
    if declared is not None and not files_target_unusable and given != declared:
        raise ValueError(f"target {given!r} does not match the seed files' target {declared!r}.")
    return given


def _declared_target(records: list[dict[str, Any]]) -> Optional[str]:
    """The target the model template declares, as the run script stores it. Every file must
    agree, and a file without one disagrees with a file that has one."""
    targets = set()
    for r in records:
        declares = r.get("model_declares")
        if declares is not None and not isinstance(declares, dict):
            raise ValueError(f"seed_{r['seed']}.json: model_declares must be an object, not {type(declares).__name__}.")
        target = (declares or {}).get("target")
        if target is not None and (not isinstance(target, str) or not target.strip()):
            raise ValueError(f"seed_{r['seed']}.json: model_declares.target must be a non-empty string.")
        targets.add(target)
    if len(targets) > 1:
        raise ValueError(f"The seed files disagree on the model's target: {sorted(str(t) for t in targets)}.")
    return next(iter(targets), None)


def _explained_periods(dataset: DataSet, location: str, last_n: Optional[int]) -> list[str]:
    if location not in dataset.locations():
        raise ValueError(f"Location {location!r} is not in the dataset.")
    periods = [period.to_string() for period in dataset[location].time_period]
    return periods[-last_n:] if last_n is not None else periods


def _read_records(folder: Path, seeds: Optional[list[int]]) -> list[dict[str, Any]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"No LIME results folder at {folder}.")
    if seeds is not None and not seeds:
        raise ValueError("seeds is empty; pass None to read every seed_*.json.")
    if seeds is None:
        paths = sorted(folder.glob("seed_*.json"), key=_seed_number)
        if not paths:
            raise FileNotFoundError(f"No seed_*.json files in {folder}.")
    else:
        paths = [folder / f"seed_{seed}.json" for seed in seeds]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing seed files in {folder}: {missing}.")
    records = []
    for path in paths:
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name} is not valid JSON: {error}.") from error
        missing_keys = [k for k in ("location", "horizon", "seed", "params", "metrics", "coefficients") if k not in record]
        if missing_keys:
            raise ValueError(f"{path.name} lacks {missing_keys}.")
        if path.stem != f"seed_{record['seed']}":
            raise ValueError(f"{path.name} holds seed {record['seed']}.")
        records.append(record)
    return records


def _seed_number(path: Path) -> tuple[int, str]:
    """Sort seed files by number (seed_2 before seed_10); a non-number name sorts last."""
    suffix = path.stem.removeprefix("seed_")
    return (int(suffix), "") if suffix.isdigit() else (math.inf, path.name)  # type: ignore[return-value]


def _shared(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The keys all seeds must agree on, from the first seed, after checking the others."""
    first = records[0]
    for key in _SHARED_KEYS:
        values = [record.get(key) for record in records]
        if any(value != values[0] for value in values):
            seeds = [record["seed"] for record in records]
            raise ValueError(f"The seed files disagree on {key!r} (seeds {seeds}): {values}.")
    return {key: first.get(key) for key in _SHARED_KEYS}


def _settings(params: dict[str, Any]) -> LimeSettings:
    missing = [name for name in _SETTING_NAMES if name not in params]
    if missing:
        raise ValueError(f"The LIME params lack {missing}.")
    return LimeSettings(**{field: params[name] for name, field in _SETTING_NAMES.items()})


def _run(record: dict[str, Any]) -> LimeRun:
    metrics = record["metrics"]
    missing = [name for name in ("r2", "n_eff") if _finite(metrics.get(name)) is None]
    if missing:
        raise ValueError(
            f"Seed {record['seed']} lacks finite metrics {missing} (run explain() with return_metrics=True)."
        )
    try:
        weights = [_weight(name, coefficient) for name, coefficient in record["coefficients"]]
    except ValueError as error:
        raise ValueError(f"seed_{record['seed']}.json: {error}") from error
    return LimeRun(
        seed=record["seed"],
        weights=weights,
        surrogate_r2=metrics["r2"],
        effective_n=metrics["n_eff"],
        # an optional metric that is NaN or infinite is unknown, not a reason to fail
        delta_eloss=_finite(metrics.get("delta_eloss")),
        auc_top_k=_finite(metrics.get("auc_top_k")),
        auc_bottom_k=_finite(metrics.get("auc_bottom_k")),
    )


def _finite(value: Any) -> Optional[float]:
    # bool is an int in Python: "r2": true must not pass as a fit of 1.0
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return value if is_number and math.isfinite(value) else None


def _weight(feature: str, coefficient: float) -> FeatureWeight:
    """One weight, with its parts from chap-core's parser (one feature at a time, so the
    feature keeps its own name and a repeated name is not merged away)."""
    try:
        segmented, whole = parse_coefficients([(feature, coefficient)])
    except ValueError as error:
        raise ValueError(f"feature {feature!r} cannot be split into input and lag: {error}") from error
    if whole:
        return FeatureWeight(feature=feature, input=feature, coefficient=coefficient)
    ((name, parts),) = segmented.items()
    ((index, value),) = parts.items()
    # chap-core gives a future step as a negative index
    if index < 0:
        return FeatureWeight(feature=feature, input=name, future_step=-index, coefficient=value)
    return FeatureWeight(feature=feature, input=name, lag=index, coefficient=value)


def _stored_segment_periods(stored: Optional[dict[str, list]]) -> Optional[dict[str, list[SegmentSpan]]]:
    """Segment periods saved by ``scripts/run_lime.py``: ``{input: [[lag, first, last], ...]}``."""
    if stored is None:
        return None
    return {
        name: [SegmentSpan(lag=lag, first_period=first, last_period=last) for lag, first, last in rows]
        for name, rows in stored.items()
    }
