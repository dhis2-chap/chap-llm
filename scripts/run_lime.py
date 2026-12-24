"""Run chap-core's LIME explain() for one forecast, once per seed, and save what load_xai() reads.

Offline tool: LIME takes minutes to hours per forecast (about 5 minutes per seed for
minimalist_example_uv on 36 months, 11 minutes per seed for Simple Multistep on 156), so
chap-llm never runs it during a request. It mirrors chap-core's ``chap explain-lime``
(``chap_core/cli_endpoints/explain.py``), with three differences:

- It **trains the model first**, on the whole CSV. ``explain()`` only predicts; without a
  trained model every prediction fails.
- It writes one ``seed_<n>.json`` per seed into ``--out``, with the metrics
  (``return_metrics=True``: ``r2`` and ``n_eff`` are required by the contract, and chap-core
  only returns them together with the faithfulness metrics).
- It is **not resumable**: every seed must explain the same trained model (``training_id``),
  and a restart trains a new one. A folder that already holds all the seeds, with the same
  settings, model and config, is left as it is; a folder with only some of them is refused
  (use a new ``--out`` folder). A failed prediction (an error or no result) is retried, since
  INLA models can crash once under emulation.

Usage (from the chap-llm repo root; public example data or synthetic data only):

    uv run python scripts/run_lime.py --model <model dir or GitHub URL> \\
        --csv <chap CSV> --location Bokeo --out <folder> [--horizon 1] [--seeds 0 1 2 3 4]

    # a chapkit model served locally: --model is its address, so give it a name
    uv run python scripts/run_lime.py --model http://127.0.0.1:8765 --chapkit \\
        --model-name chapkit_simple_multistep_model --config model_config.yaml \\
        --csv lao_admin1_monthly_names.csv --location Bokeo --out multistep/

Then ``chap_llm.adapter.xai.load_xai(<folder>)`` returns the LimeResult.

Each file holds the keys of the 2026-12-21 spike (model, csv, location, horizon, seed,
params, seconds, metrics, coefficients) plus what the adapter would otherwise have to
recompute or ask for:

- ``model_name`` (never a service address: our facts send it to the LLM) and ``model_version``
- ``model_config``: the ``--config`` YAML as chap-core parsed it, or ``null``
- ``history`` (the explained history) and ``training_id`` (one per trained model)
- ``segment_periods``: per input with history segments, ``[lag, first period, last period]``
  rows, from chap-core's segmenter (``chap_llm.adapter.xai.segment_periods``); ``null`` for a
  segmenter other than ``uniform``.
- ``model_declares``: the template's ``target``, ``required_covariates``,
  ``allow_free_additional_continuous_covariates`` and the configured
  ``additional_continuous_covariates``. The adapter reads ``target`` from it (so the facts can
  tell the model's own case history apart); it does not turn the rest into
  ``features_used_by_model``, because a template does not say whether the model reads the
  target's history (minimalist_example_uv does not; Simple Multistep does).
- ``chap_core_version``.

``csv`` is the file name only, so a local user name in a path never reaches the results.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import chap_core
from chap_core.api_types import RunConfig
from chap_core.cli_endpoints._common import (
    discover_geojson,
    get_configuration,
    load_dataset_from_csv,
    resolve_csv_path,
)
from chap_core.explainability.lime import explain
from chap_core.explainability.plot import parse_coefficients
from chap_core.models.builtin import BuiltinModelTemplate
from chap_core.models.model_template import ModelTemplate

from chap_llm.adapter.xai import explained_history, segment_periods
from chap_llm.contracts.xai import LimeSettings


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="model folder, GitHub URL or chapkit service address")
    p.add_argument("--model-name", help="name to store (default: the template's name); required for an address")
    p.add_argument("--chapkit", action="store_true", help="the model is a chapkit service")
    p.add_argument("--config", help="model configuration YAML (e.g. additional_continuous_covariates)")
    p.add_argument("--csv", required=True, help="chap CSV to train on and explain with")
    p.add_argument("--location", required=True)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--out", required=True, help="folder for seed_<n>.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--granularity", type=int, default=10)
    p.add_argument("--perturbations", type=int, default=300)
    p.add_argument("--segmenter", default="uniform")
    p.add_argument("--last-n", type=int, help="explain() last_n: restrict the history to the last n periods")
    return p.parse_args()


class Retrying:
    """Wraps the trained model: a failed prediction is retried."""

    def __init__(self, model, tries: int = 3):
        self.model, self.tries = model, tries

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict(self, *args, **kwargs):
        """A prediction that raises or returns None (chap-core then fails the seed) is retried;
        after the last try the error is raised or the None returned, for explain() to report."""
        for attempt in range(1, self.tries + 1):
            try:
                result = self.model.predict(*args, **kwargs)
            except Exception as error:  # noqa: BLE001 - log and retry any model failure
                print(f"predict failed (attempt {attempt}/{self.tries}): {type(error).__name__}", flush=True)
                if attempt == self.tries:
                    raise
                continue
            if result is not None or attempt == self.tries:
                return result
            print(f"predict returned None (attempt {attempt}/{self.tries})", flush=True)


def model_source(model: str) -> str | None:
    """Where the model came from, without local details: a public URL without user, token,
    query or fragment, a local folder by its name only, and a local service address not at all."""
    if model.startswith("https://"):
        url = urlsplit(model)
        return urlunsplit(("https", url.hostname or "", url.path, "", ""))
    if "://" in model:
        return None
    return Path(model).name


def lag_inputs(coefficients: list[tuple[str, float]]) -> list[str]:
    """The inputs with history segments, by chap-core's own name parser."""
    segmented, _ = parse_coefficients(coefficients)
    return sorted(name for name, parts in segmented.items() if any(index >= 0 for index in parts))


# the keys a finished folder must share with this run to be left as it is
RUN_KEYS = ("model", "model_name", "model_config", "location", "horizon", "params", "csv", "history")


def seeds_to_run(out: Path, seeds: list[int], expected: dict) -> list[int]:
    """The seeds to explain: all of them for a folder without seed files, none for a folder that
    already holds every seed with the same run keys. Anything else stops the run: the seeds of
    another run, or of a restart (a new training, which load_xai refuses to combine), must not
    end up in one folder."""
    present = [seed for seed in seeds if (out / f"seed_{seed}.json").exists()]
    if not present:
        return list(seeds)
    if len(present) < len(seeds):
        raise SystemExit(
            f"{out} already holds seeds {present}; a restart trains a new model, whose seeds "
            "cannot be combined with them. Use a new --out folder."
        )
    for seed in seeds:
        name = f"seed_{seed}.json"
        try:
            existing = json.loads((out / name).read_text())
        except json.JSONDecodeError:
            raise SystemExit(f"{name} is broken; use a new --out folder.") from None
        differ = [key for key in RUN_KEYS if existing.get(key) != expected.get(key)]
        if differ:
            raise SystemExit(f"{name} was written with other {differ}; use a new --out folder.")
    return []


def finite_or_none(value) -> float | None:
    """A metric as a float, or None when it is NaN or infinite (JSON has no NaN)."""
    value = float(value)
    return value if math.isfinite(value) else None


def write_atomically(path: Path, text: str) -> None:
    """Write via a temporary file, so an interrupted run never leaves a half-written seed file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> None:
    a = parse_args()
    params = dict(
        granularity=a.granularity, num_perturbations=a.perturbations, surrogate_name="ridge",
        segmenter_name=a.segmenter, sampler_name="background", weighter_name="pairwise", last_n=a.last_n,
    )
    settings = LimeSettings(
        granularity=a.granularity, num_perturbations=a.perturbations, surrogate="ridge",
        segmenter=a.segmenter, sampler="background", weighter="pairwise",
    )

    csv_path, url_geojson = resolve_csv_path(a.csv)
    dataset = load_dataset_from_csv(csv_path, url_geojson or discover_geojson(csv_path))
    if a.location not in dataset.locations():
        raise SystemExit(f"Location {a.location!r} is not in {a.csv}.")

    run_config = RunConfig(is_chapkit_model=a.chapkit)
    template = ModelTemplate.from_directory_or_github_url(
        a.model, base_working_dir=run_config.runs_dir, ignore_env=run_config.ignore_environment,
        run_dir_type="use_existing", is_chapkit_model=run_config.is_chapkit_model, as_chapkit=run_config.as_chapkit,
    )
    configuration = get_configuration(a.config)

    if isinstance(template, BuiltinModelTemplate):
        raise SystemExit(f"chap explain does not support built-in models such as {a.model!r}")

    run_history = explained_history(dataset, a.location, a.last_n)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with template:
        info = template.model_template_config
        model_name = a.model_name or info.name
        if "://" in model_name:
            raise SystemExit(f"The model name would be the address {model_name!r}; pass --model-name.")
        run = {
            "model": model_source(a.model),
            "model_name": model_name,
            "model_config": None if configuration is None else configuration.model_dump(mode="json"),
            "location": a.location, "horizon": a.horizon, "params": params,
            "csv": Path(a.csv).name, "history": run_history,
        }
        todo = seeds_to_run(out, a.seeds, run)
        if not todo:
            print(f"all seeds already in {out}, nothing to do", flush=True)
            return
        declares = {
            "target": info.target,
            "required_covariates": list(info.required_covariates),
            "allow_free_additional_continuous_covariates": info.allow_free_additional_continuous_covariates,
            "additional_continuous_covariates": list(getattr(configuration, "additional_continuous_covariates", None) or []),
        }
        estimator = template.get_model(configuration)()
        start = time.perf_counter()
        estimator.train(dataset)  # explain() only predicts
        training_id = uuid.uuid4().hex  # every seed explained by this trained model shares it
        print(f"trained in {time.perf_counter() - start:.0f}s", flush=True)
        estimator = Retrying(estimator)

        for seed in todo:
            start = time.perf_counter()
            coefficients, metrics = explain(
                model=estimator, dataset=dataset, location=a.location, horizon=a.horizon, seed=seed,
                save=False, plot=False, return_metrics=True, **params,
            )
            seconds = time.perf_counter() - start
            periods = segment_periods(
                dataset, a.location, lag_inputs(coefficients), settings,
                last_n=a.last_n, expected_history=run_history,
            )
            record = {
                **run,
                "model_version": info.version,
                "training_id": training_id,
                "seed": seed,
                "seconds": round(seconds, 1),
                "metrics": {k: finite_or_none(v) for k, v in metrics.items()},
                "coefficients": [[name, float(c)] for name, c in coefficients],
                "segment_periods": None if periods is None else {
                    name: [[s.lag, s.first_period, s.last_period] for s in spans] for name, spans in periods.items()
                },
                "model_declares": declares,
                "chap_core_version": chap_core.__version__,
            }
            write_atomically(out / f"seed_{seed}.json", json.dumps(record, indent=2))
            top = ", ".join(f"{n} {c:+.3f}" for n, c in coefficients[:4])
            print(f"seed {seed}: {seconds:.0f}s r2={metrics['r2']:.3f} top: {top}", flush=True)


if __name__ == "__main__":
    main()
