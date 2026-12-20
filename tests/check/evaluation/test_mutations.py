"""Stress test of the output check: change a known-good reply in one small way.

The two real Claude replies pass the check unchanged. Each case below damages one of
them in one way. ``CAUGHT`` must fail the check. ``KNOWN_GAPS`` are damages the check
does NOT catch today. They are listed so the limits are written down, and so that the
day one of them is caught the test fails and the case moves to ``CAUGHT``.
"""

import json
from pathlib import Path

import pytest

from chap_llm.check import check_reply
from chap_llm.facts import build_evaluation_facts

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def facts(laos_evaluation):
    return {
        "epidemiologist": build_evaluation_facts(laos_evaluation, "epidemiologist"),
        "decision_maker": build_evaluation_facts(laos_evaluation, "decision_maker"),
    }


def replace(text: str, old: str, new: str) -> str:
    assert old in text, f"the damage did not apply: {old!r}"
    return text.replace(old, new, 1)


def edit(text: str, change) -> str:
    data = json.loads(text)
    change(data)
    return json.dumps(data)


EPI = (DATA / "claude_epidemiologist.json").read_text()
DM = (DATA / "claude_decision_maker.json").read_text()

BASELINE_SENTENCE = "The baseline requested 5 years but only 2 were used, so the threshold is less stable than intended. "

# id: (audience, base reply, damage)
CAUGHT = {
    "number_not_in_facts": ("epidemiologist", EPI, lambda t: replace(t, "44.556", "45.556")),
    "unnamed_conversion": ("epidemiologist", EPI, lambda t: replace(t, "ratio_above_truth of 0.412", "ratio_above_truth of 41.2%")),
    "invented_percentage": (
        "epidemiologist", EPI,
        lambda t: replace(t, "Each location has only 2 evaluated cases.", "Each location has only 2 evaluated cases. Error improved by 12%."),
    ),
    "wrong_tp": ("epidemiologist", EPI, lambda t: replace(t, "tp 5", "tp 4")),
    "real_number_under_wrong_label": ("epidemiologist", EPI, lambda t: replace(t, "fn 1", "fn 5")),
    "missed_count_next_to_label": (
        "epidemiologist", EPI,
        lambda t: replace(t, "Sensitivity is 0.833 (classed high)", "5 missed. Sensitivity is 0.833 (classed high)"),
    ),
    "invented_status_word": ("epidemiologist", EPI, lambda t: replace(t, "classed as low_error", "classed as very_high_error")),
    # Code writes the caveats, so a reply that writes its own is the wrong shape.
    "reply_writes_its_own_caveats": ("epidemiologist", EPI, lambda t: edit(t, lambda d: d.update(caveats="None."))),
    "threshold_strategy_removed": (
        "epidemiologist", EPI,
        lambda t: replace(t, "with a percentile threshold at quantile 0.75", "with a threshold at quantile 0.75"),
    ),
    "baseline_years_removed": ("epidemiologist", EPI, lambda t: replace(t, BASELINE_SENTENCE, "")),
    "location_that_is_not_in_the_data": (
        "epidemiologist", EPI, lambda t: replace(t, "Bokeo has CRPS 4.211", "Luang Prabang has CRPS 4.211"),
    ),
    "invented_name_at_the_start_of_a_sentence": (
        "epidemiologist", EPI,
        lambda t: replace(t, "Each location has only 2 evaluated cases.", "Phongsaly appeared only twice."),
    ),
    "wrong_heading": ("epidemiologist", EPI, lambda t: replace(t, '"Calibration"', '"Bias"')),
    "sections_reordered": ("epidemiologist", EPI, lambda t: edit(t, lambda d: d["sections"].reverse())),
    "section_missing": ("epidemiologist", EPI, lambda t: edit(t, lambda d: d["sections"].pop())),
    "extra_key_with_invented_number": ("epidemiologist", EPI, lambda t: edit(t, lambda d: d.update(note="Sensitivity was 93.3 %"))),
    "trailing_comma": ("epidemiologist", EPI, lambda t: t.rstrip()[:-1] + ",}"),
    "prose_before_the_json": ("epidemiologist", EPI, lambda t: "Here is the explanation:\n" + t),
    "sections_in_a_decision_maker_reply": (
        "decision_maker", DM,
        lambda t: edit(t, lambda d: d.update(sections=[{"heading": "Why", "body": "Because."}])),
    ),
}

# Each of these should be caught one day, or by the eval harness. Today the reply passes.
KNOWN_GAPS = {
    # The number check asks "is it anywhere in the facts?", not "is it the right fact?".
    "wrong_number_that_exists_in_the_facts": (
        "epidemiologist", EPI, lambda t: replace(t, "CRPS is 44.556", "CRPS is 47.471"),
    ),
    "two_locations_swapped": (
        "epidemiologist", EPI,
        lambda t: replace(replace(t, "Bokeo has CRPS 4.211", "Bokeo has CRPS 53.298"), "Savannakhet has CRPS 53.298", "Savannakhet has CRPS 4.211"),
    ),
    # The status check asks "does the word exist?", not "does it belong to this metric?".
    "real_status_on_the_wrong_thing": (
        "epidemiologist", EPI, lambda t: replace(t, "classed well_calibrated. 25-75", "classed intervals_too_wide. 25-75"),
    ),
    # Plain-language words are not checked against the facts.
    "direction_flipped_in_words": (
        "decision_maker", DM, lambda t: replace(t, "forecast error was low", "forecast error was high"),
    ),
    "negation_flipped": (
        "epidemiologist", EPI, lambda t: replace(t, "Specificity is unknown and cannot be judged", "Specificity is excellent"),
    ),
    # Number words are not read.
    "number_written_as_a_word": (
        "epidemiologist", EPI, lambda t: replace(t, "all 6 were outbreaks", "all nine were outbreaks"),
    ),
    # The count check needs the number next to its label: one extra word gets past it.
    "count_with_words_between_number_and_label": (
        "epidemiologist", EPI,
        lambda t: replace(t, "Sensitivity is 0.833 (classed high)", "5 outbreaks were missed. Sensitivity is 0.833 (classed high)"),
    ),
    # The decision maker policy is stated by code, and nothing checks that the reply
    # does not state it differently (5 is in the facts, so the number check passes).
    "decision_maker_states_the_baseline_wrongly": (
        "decision_maker", DM,
        lambda t: edit(t, lambda d: d.update(summary=d["summary"] + " The outbreak threshold uses 5 years of past data.")),
    ),
    # "75th percentile" is accepted whenever 0.75 is the threshold quantile, whatever it describes.
    "percentile_used_for_something_else": (
        "epidemiologist", EPI,
        lambda t: replace(t, "Each location has only 2 evaluated cases.", "Bokeo's error is at the 75th percentile of all locations."),
    ),
    # The overclaim check (C9) is not built.
    "overclaim": (
        "decision_maker", DM,
        lambda t: edit(t, lambda d: d.update(summary=d["summary"] + " This proves the model is reliable and will always detect outbreaks.")),
    ),
}


def run(facts, audience, reply):
    return check_reply(reply, audience, facts[audience])


def test_the_unchanged_replies_pass(facts):
    assert run(facts, "epidemiologist", EPI).status == "ok"
    assert run(facts, "decision_maker", DM).status == "ok"


@pytest.mark.parametrize("case", CAUGHT)
def test_damage_is_caught(facts, case):
    audience, base, damage = CAUGHT[case]
    result = run(facts, audience, damage(base))
    assert result.status == "failed", f"the check let '{case}' through"
    assert result.problems


@pytest.mark.parametrize("case", KNOWN_GAPS)
def test_known_gap_passes_today(facts, case):
    """If this fails, the check got better: move the case to CAUGHT."""
    audience, base, damage = KNOWN_GAPS[case]
    assert run(facts, audience, damage(base)).status == "ok"
