"""Hand-made XAI facts dicts, following the "Facts keys" table in ARCHITECTURE.md ("XAI (LIME)").

The facts lane builds ``build_xai_facts`` in parallel, so the prompt and check tests use
these instead. They mirror the two runs in ``tests/factories_xai.py`` (FINDINGS §22):

- "minimalist": temperature and rainfall push the forecast down in every seed, good fit
  (median R² 0.95); the 11 other features (10 case-history segments, population) are not
  reliable. Case-history periods from the 36-month example data (lag_0 is 2012-04 to 2012-12).
- "multistep": recent cases push it up, rainfall and temperature push it down; weak fit
  (median R² 0.17); 11 features not reliable, among them humidity, which the model does not use.
  The drivers are in the facts' order, largest mean |coefficient| first: recent cases
  (0.42) just above rainfall (0.40).
- "no_driver": judged, but no input qualified.
- "not_judged": two runs only, so no main driver was judged (``main_drivers`` is None).

Assumed where the table leaves it open: driver names are lower case plain words ("mean
temperature", "cases in 2009-04 to 2010-12"); for audiences other than the
epidemiologist, ``n_unreliable`` and ``unreliable_features`` are left out and
``surrogate_fit`` has no ``r2`` key.
"""

from __future__ import annotations

import copy
from typing import Any

_MODELS = {
    "minimalist": {"name": "minimalist_example_uv", "version": "5cd8a12"},
    "multistep": {"name": "chapkit_simple_multistep_model", "version": "409ec80d"},
}

_MINIMALIST_HISTORY = [
    "cases in 2012-04 to 2012-12", "cases in 2012-01 to 2012-03", "cases in 2011-10 to 2011-12",
    "cases in 2011-07 to 2011-09", "cases in 2011-04 to 2011-06", "cases in 2011-01 to 2011-03",
    "cases in 2010-10 to 2010-12", "cases in 2010-07 to 2010-09", "cases in 2010-04 to 2010-06",
    "cases in 2010-01 to 2010-03",
]

_MULTISTEP_OLDER_HISTORY = [
    "cases in 2008-01 to 2009-03", "cases in 2006-10 to 2007-12", "cases in 2005-07 to 2006-09",
    "cases in 2004-04 to 2005-06", "cases in 2003-01 to 2004-03", "cases in 2001-10 to 2002-12",
    "cases in 2000-07 to 2001-09", "cases in 1999-04 to 2000-06", "cases in 1998-01 to 1999-03",
]

_EPIDEMIOLOGIST_FACTS: dict[str, dict[str, Any]] = {
    "minimalist": {
        "result_type": "xai",
        "audience": "epidemiologist",
        "model": _MODELS["minimalist"],
        "forecast": {"location": "Bokeo", "horizon": 1},
        "n_seeds": 5,
        "main_drivers": [
            {"name": "mean temperature", "direction": "down", "declared_by_model": None},
            {"name": "rainfall", "direction": "down", "declared_by_model": None},
        ],
        "n_unreliable_inputs": 2,
        "n_unreliable": 11,
        "unreliable_features": [*_MINIMALIST_HISTORY, "population"],
        "surrogate_fit": {"status": "good", "r2": 0.95},
        "caveats": ["single_forecast", "not_causal", "thresholds_unvalidated", "unreliable_inputs"],
    },
    "multistep": {
        "result_type": "xai",
        "audience": "epidemiologist",
        "model": _MODELS["multistep"],
        "forecast": {"location": "Bokeo", "horizon": 1},
        "n_seeds": 5,
        "main_drivers": [
            {"name": "cases in 2009-04 to 2010-12", "direction": "up", "declared_by_model": None},
            {"name": "rainfall", "direction": "down", "declared_by_model": None},
            {"name": "mean temperature", "direction": "down", "declared_by_model": None},
        ],
        "n_unreliable_inputs": 2,
        "n_unreliable": 11,
        "unreliable_features": [*_MULTISTEP_OLDER_HISTORY, "population", "mean relative humidity"],
        "surrogate_fit": {"status": "weak", "r2": 0.17},
        "caveats": ["single_forecast", "not_causal", "thresholds_unvalidated", "unreliable_inputs", "weak_surrogate_fit"],
    },
    "no_driver": {
        "result_type": "xai",
        "audience": "epidemiologist",
        "model": _MODELS["multistep"],
        "forecast": {"location": "Bokeo", "horizon": 1},
        "n_seeds": 5,
        "main_drivers": [],
        "n_unreliable_inputs": 5,
        "n_unreliable": 14,
        "unreliable_features": [
            "cases in 2009-04 to 2010-12", *_MULTISTEP_OLDER_HISTORY,
            "rainfall", "mean temperature", "population", "mean relative humidity",
        ],
        "surrogate_fit": {"status": "weak", "r2": 0.13},
        "caveats": ["single_forecast", "not_causal", "thresholds_unvalidated", "unreliable_inputs", "no_main_driver", "weak_surrogate_fit"],
    },
    "not_judged": {
        "result_type": "xai",
        "audience": "epidemiologist",
        "model": _MODELS["multistep"],
        "forecast": {"location": "Bokeo", "horizon": 1},
        "n_seeds": 2,
        "main_drivers": None,
        "n_unreliable_inputs": None,
        "n_unreliable": None,
        "unreliable_features": None,
        "surrogate_fit": {"status": "weak", "r2": 0.21},
        "caveats": ["single_forecast", "not_causal", "thresholds_unvalidated", "too_few_runs", "weak_surrogate_fit"],
    },
}

EXAMPLES = tuple(_EPIDEMIOLOGIST_FACTS)


def xai_facts(example: str, audience: str = "epidemiologist") -> dict[str, Any]:
    """The facts for one example and audience: only the epidemiologist gets the
    not-reliable feature names and count, and the R²."""
    facts = copy.deepcopy(_EPIDEMIOLOGIST_FACTS[example])
    facts["audience"] = audience
    if audience != "epidemiologist":
        del facts["n_unreliable"]
        del facts["unreliable_features"]
        del facts["surrogate_fit"]["r2"]
    return facts
