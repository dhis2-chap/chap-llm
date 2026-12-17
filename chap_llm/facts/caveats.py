"""The caveat sentences: written by code, not by the LLM.

The facts layer lists the caveat codes that apply (``facts["caveats"]``). This module
turns each code into one fixed sentence for the audience. The LLM does not write
caveats, so none can be dropped or reworded, and the same code gives the same text
every time.

Tone per audience:
- epidemiologist: technical terms are fine.
- district_health_officer: plain words about signals and what they can be trusted for.
- decision_maker: short, no metric names.

A sentence in CAVEAT_TEXTS has no digits and no code words (the tests enforce this).
Every code the facts layer can emit needs a sentence for every audience (the tests
enforce this too).

One exception: the decision maker also gets a sentence about how outbreaks were
defined, with code ``alert_policy`` (``ALERT_POLICY_CODE``), because its short reply
does not state it. That sentence is computed from the facts, so it has digits (the
years of past data) and no entry in CAVEAT_TEXTS. It replaces ``short_baseline``, which
would say the same thing. See ``POLICY_STATED_BY_CODE``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from chap_llm.contracts.audience import validate_audience


class Caveat(BaseModel):
    """One limitation, as returned to the caller: the code and its sentence."""

    code: str
    text: str


CAVEAT_TEXTS: dict[str, dict[str, str]] = {
    "backtest_only": {
        "epidemiologist": "This is a backtest of past performance, not an assessment of live signals.",
        "district_health_officer": "These results describe how the model did on past data, not how it will do on new signals.",
        "decision_maker": "These results come from a test on past data only.",
    },
    "thresholds_unvalidated": {
        "epidemiologist": "The cut-offs behind labels such as low error or high are provisional and not yet validated by experts, so the labels are indicative.",
        "district_health_officer": "The ratings used here, such as low error or high, are provisional and have not been checked by experts yet.",
        "decision_maker": "The ratings used here have not been validated by experts yet.",
    },
    "short_baseline": {
        "epidemiologist": "The outbreak threshold used fewer years of past data than requested, so it is less reliable.",
        "district_health_officer": "The outbreak threshold was set from fewer past years than planned, so it may not be reliable.",
        "decision_maker": "The outbreak threshold rests on less past data than planned.",
    },
    "no_outbreaks": {
        "epidemiologist": "There were no outbreaks in the test period, so outbreak detection cannot be judged.",
        "district_health_officer": "No outbreaks happened in the test period, so we cannot tell how well outbreaks are caught.",
        "decision_maker": "No outbreaks occurred in the test, so outbreak detection cannot be judged.",
    },
    "few_outbreaks": {
        "epidemiologist": "There were too few outbreaks in the test period to judge outbreak detection reliably.",
        "district_health_officer": "There were too few outbreaks in the test period to say how well outbreaks are caught.",
        "decision_maker": "Too few outbreaks occurred in the test to judge outbreak detection.",
    },
    "no_non_outbreaks": {
        "epidemiologist": "Every place and period in the test had an outbreak, so specificity cannot be judged.",
        "district_health_officer": "Every place and period in the test had an outbreak, so we cannot tell how often the model raises false alarms.",
        "decision_maker": "The test cannot show how often the model raises false alarms.",
    },
    "few_non_outbreaks": {
        "epidemiologist": "There were too few places and periods without an outbreak in the test to judge specificity reliably.",
        "district_health_officer": "There were too few places and periods without an outbreak in the test to say how often the model raises false alarms.",
        "decision_maker": "The test is too small to show how often the model raises false alarms.",
    },
    "small_evaluation_sample": {
        "epidemiologist": "The evaluation sample is small, so all estimates are uncertain.",
        "district_health_officer": "The test covers only a small number of cases, so all results are uncertain.",
        "decision_maker": "The test is small, so all results are uncertain.",
    },
    "few_splits": {
        "epidemiologist": "Only a few train and test splits were used, so the results may not be stable across time.",
        "district_health_officer": "The model was tested over only a few time periods, so results may change with other periods.",
        "decision_maker": "The model was tested over only a few time periods.",
    },
    "accuracy_unclassified": {
        "epidemiologist": "The forecast accuracy could not be rated, so no claim is made about it.",
        "district_health_officer": "The accuracy of the forecasts could not be rated, so nothing is claimed about it.",
        "decision_maker": "The accuracy of the forecasts could not be rated.",
    },
    "model_version_unknown": {
        "epidemiologist": "The model version is unknown, so these results cannot be tied to a specific model release.",
        "district_health_officer": "The model version is not known, so these results cannot be linked to a specific version of the model.",
        "decision_maker": "The model version is not known, so the results cannot be linked to a specific release.",
    },
}


def validate_caveat_codes(codes: Any) -> list[str]:
    """Return the codes if they are a list of known caveat codes, else raise ValueError.

    The facts layer always gives a list of known codes, so anything else is a bug. The
    prompt builder calls this, so a bad code stops the run before the LLM call.
    """
    if not isinstance(codes, (list, tuple)) or not all(isinstance(code, str) for code in codes):
        raise ValueError("facts['caveats'] must be a list of caveat codes (strings).")
    for code in codes:
        if code not in CAVEAT_TEXTS:
            raise ValueError(f"No caveat sentence for the code {code!r}. Add it to CAVEAT_TEXTS.")
    return list(codes)


# Audiences whose reply does not state the signal policy: code writes it as the first
# caveat instead. The decision maker reply is a two-sentence summary with no sections.
POLICY_STATED_BY_CODE = frozenset({"decision_maker"})

# The code of the computed policy sentence. It is not in CAVEAT_TEXTS.
ALERT_POLICY_CODE = "alert_policy"


def build_caveats(codes: Any, audience: str, alert_policy: dict[str, Any] | None = None) -> list[Caveat]:
    """The sentences for these codes, in the same order, for this audience.

    For an audience in ``POLICY_STATED_BY_CODE``, a sentence about how outbreaks were
    defined (code ``alert_policy``) comes first, built from ``alert_policy`` in the facts,
    and ``short_baseline`` is left out because that sentence already gives the years.
    Raises ValueError for an unknown audience or bad codes: a caveat must never be
    dropped silently.
    """
    aud = validate_audience(audience)
    codes = validate_caveat_codes(codes)
    caveats = []
    if aud in POLICY_STATED_BY_CODE and alert_policy:
        caveats.append(Caveat(code=ALERT_POLICY_CODE, text=_policy_sentence(alert_policy)))
        codes = [code for code in codes if code != "short_baseline"]
    for code in codes:
        caveats.append(Caveat(code=code, text=CAVEAT_TEXTS[code][aud]))
    return caveats


def _policy_sentence(policy: dict[str, Any]) -> str:
    """For example: "Outbreaks were defined with a percentile threshold based on 2 of
    the 5 requested years of past data, so the outbreak threshold may be less reliable."
    The numbers come straight from the facts. The warning at the end is what the
    short_baseline caveat would have said (this sentence replaces it)."""
    sentence = f"Outbreaks were defined with a {policy['strategy'].replace('_', ' ')} threshold"
    used, requested = policy.get("baseline_years_used"), policy.get("baseline_years_requested")
    if used is not None and requested is not None and used < requested:
        sentence += (
            f" based on {used} of the {requested} requested years of past data,"
            " so the outbreak threshold may be less reliable"
        )
    elif used is not None:
        sentence += f" based on {used} year{'' if used == 1 else 's'} of past data"
    return sentence + "."
