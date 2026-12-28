"""Make the synthetic XAI eval inputs from the real minimalist seed files.

Two cases that no real LIME run in tests/data/xai/ gives, for the eval harness
(FINDINGS section 26, bigger eval step 2). Each folder is a copy of
``tests/data/xai/minimalist/seed_<n>.json`` with only the coefficients changed, and a
``synthetic`` key that says what was changed. Everything else (model, location, settings,
metrics, training id) stays as in the real files, so ``load_xai`` reads them as one run.

- ``synthetic_no_main_driver``: every coefficient of seeds 1 and 3 has its sign flipped.
  No feature then keeps one direction over the five seeds, so drivers are judged and none
  qualifies (an empty ``main_drivers``, caveat ``no_main_driver``).
- ``synthetic_too_few_features``: every feature except the four with the largest weight
  in seed 0 gets the coefficient 0 in every seed. Fewer than ``MIN_FEATURES`` features have
  weight, so nothing is judged (caveat ``too_few_features``).

Usage (from the repo root): ``uv run python scripts/make_synthetic_xai.py``. The output is
the same every time, so the hashes in ``tests/data/example_hashes.txt`` stay valid.
"""

from __future__ import annotations

import json
from pathlib import Path

XAI = Path(__file__).resolve().parents[1] / "tests" / "data" / "xai"
SOURCE = XAI / "minimalist"
SEEDS = range(5)
FLIPPED_SEEDS = {1, 3}
KEPT_FEATURES = 4


def _write(folder: Path, seed: int, record: dict) -> None:
    folder.mkdir(exist_ok=True)
    (folder / f"seed_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    records = {seed: json.loads((SOURCE / f"seed_{seed}.json").read_text()) for seed in SEEDS}

    for seed, record in records.items():
        flip = seed in FLIPPED_SEEDS
        _write(XAI / "synthetic_no_main_driver", seed, {
            **record,
            "coefficients": [[name, -c if flip else c] for name, c in record["coefficients"]],
            "synthetic": "From minimalist/seed_%d.json; every coefficient of seeds 1 and 3 has its sign flipped." % seed,
        })

    kept = {name for name, _ in sorted(records[0]["coefficients"], key=lambda nc: -abs(nc[1]))[:KEPT_FEATURES]}
    for seed, record in records.items():
        _write(XAI / "synthetic_too_few_features", seed, {
            **record,
            "coefficients": [[name, c if name in kept else 0.0] for name, c in record["coefficients"]],
            "synthetic": "From minimalist/seed_%d.json; every coefficient except %s is 0." % (seed, ", ".join(sorted(kept))),
        })


if __name__ == "__main__":
    main()
