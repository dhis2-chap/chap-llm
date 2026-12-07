"""The caveat sentences: written by code, not by the LLM.

The facts layer lists the caveat codes that apply (``facts["caveats"]``). This module
turns each code into one fixed sentence for the audience. The LLM does not write
caveats, so none can be dropped or reworded, and the same code gives the same text
every time.

Tone per audience:
- epidemiologist: technical terms are fine.
- district_health_officer: plain words about alerts and what they can be trusted for.
- decision_maker: short, no metric names.

A sentence has no digits and no code words (the tests enforce this). Every code the
facts layer can emit needs a sentence for every audience (the tests enforce this too).
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel

from chap_llm.contracts.audience import validate_audience


class Caveat(BaseModel):
    """One limitation, as returned to the caller: the code and its sentence."""

    code: str
    text: str


CAVEAT_TEXTS: dict[str, dict[str, str]] = {
    "backtest_only": {
        "epidemiologist": "This is a backtest of past performance, not an assessment of live alerts.",
        "district_health_officer": "These results describe how the system did on past data, not how it will do on new alerts.",
        "decision_maker": "These results come from a test on past data only.",
    },
    "thresholds_unvalidated": {
        "epidemiologist": "The bands behind labels such as low error or high are provisional and not yet validated by experts, so the labels are indicative.",
        "district_health_officer": "The ratings used here, such as low error or high, are provisional and have not been checked by experts yet.",
        "decision_maker": "The ratings used here have not been validated by experts yet.",
    },
    "short_baseline": {
        "epidemiologist": "The outbreak threshold used fewer baseline years than requested, so it is less stable.",
        "district_health_officer": "The outbreak level was set from fewer past years than planned, so it may not be reliable.",
        "decision_maker": "The outbreak level rests on less past data than planned.",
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
        "epidemiologist": "There were no non-outbreak periods in the test, so specificity cannot be judged.",
        "district_health_officer": "Every period in the test had an outbreak, so we cannot tell how often the system raises false alarms.",
        "decision_maker": "The test cannot show how often the system raises false alarms.",
    },
    "few_non_outbreaks": {
        "epidemiologist": "There were too few non-outbreak periods in the test to judge specificity reliably.",
        "district_health_officer": "There were too few quiet periods in the test to say how often the system raises false alarms.",
        "decision_maker": "The test is too small to show how often the system raises false alarms.",
    },
    "small_evaluation_sample": {
        "epidemiologist": "The evaluation sample is small, so all estimates are uncertain.",
        "district_health_officer": "The test covers only a small number of cases, so all results are uncertain.",
        "decision_maker": "The test is small, so all results are uncertain.",
    },
    "few_splits": {
        "epidemiologist": "Only a few train and test splits were used, so the results may not be stable across time.",
        "district_health_officer": "The system was tested over only a few time periods, so results may change with other periods.",
        "decision_maker": "The system was tested over only a few time periods.",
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


def build_caveats(codes: Iterable[str], audience: str) -> list[Caveat]:
    """The sentences for these codes, in the same order, for this audience.

    Raises ValueError for an unknown audience or a code without a sentence: a caveat
    must never be dropped silently.
    """
    aud = validate_audience(audience)
    caveats = []
    for code in codes:
        if code not in CAVEAT_TEXTS:
            raise ValueError(f"No caveat sentence for the code {code!r}. Add it to CAVEAT_TEXTS.")
        caveats.append(Caveat(code=code, text=CAVEAT_TEXTS[code][aud]))
    return caveats
