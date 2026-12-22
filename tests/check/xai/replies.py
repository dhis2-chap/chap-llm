"""Hand-written good XAI replies for the sample facts, and a helper to run the XAI checks.

``check_reply`` for xai needs the facts lane's caveat sentences (``facts/xai/caveats.py``),
so until they are registered these tests parse the reply and run the XAI check steps
directly, the same two stages ``check_reply`` runs.
"""

from __future__ import annotations

import json

from chap_llm.check.parse import parse_reply
from chap_llm.check.xai.steps import xai_check_steps
from chap_llm.contracts.audience import SECTION_HEADINGS


def reply(summary: str, *bodies: str) -> str:
    """A reply with the summary and one body per section heading of the audience (by count)."""
    for audience, headings in SECTION_HEADINGS["xai"].items():
        if len(headings) == len(bodies):
            return json.dumps({"summary": summary, "sections": [
                {"heading": h, "body": b} for h, b in zip(headings, bodies)
            ]}, ensure_ascii=False)
    raise AssertionError(f"No xai audience has {len(bodies)} sections.")


def run_checks(text: str, audience: str, facts: dict) -> dict[str, list[str]]:
    """Step name -> problems. Parse problems come back under "parse"."""
    parsed = parse_reply(text, audience, result_type="xai")
    if parsed.status == "failed":
        return {"parse": parsed.problems}
    return xai_check_steps(parsed.explanation, facts, audience)


def failed(steps: dict[str, list[str]]) -> list[str]:
    return [step for step, problems in steps.items() if problems]


# (example, audience) -> a reply that passes every check.
GOOD = {
    ("minimalist", "epidemiologist"): reply(
        "For this forecast for Bokeo, the model leaned mainly on mean temperature and rainfall, "
        "and both pushed the forecast down.",
        "Mean temperature pushed the forecast down, and it mattered most. Rainfall also pushed the forecast down.",
        "All 5 runs agreed on these two drivers. The surrogate fit was good, with a median R² of 0.95. "
        "The other 11 inputs, the case history from 2010-01 to 2012-12 and population, had no reliable effect.",
        "This shows what the model relied on for this one forecast, not what causes outbreaks. "
        "It gives the direction of each driver, not the size of its effect.",
    ),
    ("multistep", "epidemiologist"): reply(
        "For this forecast for Bokeo, recent cases in 2009-04 to 2010-12 pushed the forecast up, "
        "while rainfall and mean temperature pushed it down.",
        "Cases in 2009-04 to 2010-12 pushed the forecast up and mattered most. Rainfall pushed the forecast "
        "down. Mean temperature also pushed the forecast down.",
        "All 5 runs agreed on these three drivers. The surrogate fit was weak, with a median R² of 0.17, so "
        "this explanation is only partial. The other 11 inputs had no reliable effect: older case history "
        "from 1998-01 to 2009-03, population and mean relative humidity.",
        "This shows what the model relied on, not what causes outbreaks. The model also reacts to "
        "combinations of inputs that a straight-line summary cannot show.",
    ),
    ("no_driver", "epidemiologist"): reply(
        "No input stood out for this forecast for Bokeo: none pushed the forecast the same way in every run.",
        "There is no main driver: no input pushed the forecast in the same direction in all 5 runs.",
        "All 14 inputs had no reliable effect. The surrogate fit was weak, with a median R² of 0.13, so the "
        "explanation is partial.",
        "This shows what the model relied on, not what causes outbreaks.",
    ),
    ("minimalist", "district_health_officer"): reply(
        "For Bokeo, the model leaned on mean temperature and rainfall, and both pushed this forecast down.",
        "Mean temperature pushed the forecast down. Rainfall pushed it down too.",
        "All 5 runs agreed on these drivers. This shows what the model relied on, not what causes outbreaks.",
    ),
    ("multistep", "district_health_officer"): reply(
        "For Bokeo, the model leaned on cases in 2009-04 to 2010-12, which pushed the forecast up, and on "
        "rainfall and mean temperature, which pushed it down.",
        "Cases in 2009-04 to 2010-12 pushed the forecast up. Rainfall pushed it down. Mean temperature "
        "pushed it down too.",
        "All 5 runs agreed on these drivers, but the explanation is only partial. It shows what the model "
        "relied on, not what causes outbreaks.",
    ),
    ("no_driver", "district_health_officer"): reply(
        "For Bokeo, no input stood out: none pushed the forecast the same way in every run.",
        "No main driver was found.",
        "The 5 runs did not agree on any input, and the explanation is only partial. This shows what the "
        "model relied on, not what causes outbreaks.",
    ),
    ("minimalist", "decision_maker"): reply(
        "The model's forecast for Bokeo was pushed down by mean temperature and rainfall, and every run "
        "agreed on this. This shows what the model relied on, not what causes outbreaks."
    ),
    ("multistep", "decision_maker"): reply(
        "The model's forecast for Bokeo was pushed up by cases in 2009-04 to 2010-12 and pushed down by "
        "rainfall and mean temperature. Every run agreed on these, but the explanation is only partial. "
        "This shows what the model relied on, not what causes outbreaks."
    ),
    ("no_driver", "decision_maker"): reply(
        "No input stood out for the model's forecast for Bokeo, so it is unclear what the model leaned on. "
        "This shows what the model relied on, not what causes outbreaks."
    ),
}
