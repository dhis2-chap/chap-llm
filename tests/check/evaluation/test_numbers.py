"""Tests for the output check, step 2: every number in the text must be in the facts."""

import json
from pathlib import Path

import pytest

from chap_llm.check import check_reply
from tests.check.helpers import epidemiologist_sections
from chap_llm.facts import build_evaluation_facts

DATA = Path(__file__).parents[1] / "data"

# Small hand-made facts: only the numbers these tests need.
FACTS = {
    "audience": "epidemiologist",
    "metadata": {"n_splits": 2, "n_locations": 3, "model_name": "chap_ewars_v2"},
    "accuracy": {"crps": 44.556, "crps_norm": 0.123},
    "interval_coverage": {"coverage_10_90": 0.833, "coverage_10_90_nominal": 0.8},
    "locations": [{"location": "Region 12", "n_evaluated": 2}],
    "outbreak_detection": {
        "sensitivity": 0.833,
        "counts": {"tp": 5, "fn": 1},
        "quantile": 0.75,  # not inside alert_policy: these tests are about numbers only
    },
    "baseline_years": [5, 2],
    "population": 1234,
}


def check(summary="Fine.", body="Fine."):
    reply = json.dumps({
        "summary": summary,
        "sections": epidemiologist_sections(body),
    })
    return check_reply(reply, "epidemiologist", FACTS)


# ── numbers that are fine ─────────────────────────────────────────────────────

def test_numbers_that_are_in_the_facts_pass():
    result = check(
        summary="CRPS is 44.556 over 2 splits and 3 locations.",
        body="Sensitivity is 0.833: 5 caught, 1 missed. The threshold uses quantile 0.75, with 2 of 5 baseline years.",
    )
    assert result.status == "ok", result.problems


def test_same_value_written_differently_passes():
    assert check(body="The nominal coverage is 0.80 and CRPS 44.5560.").status == "ok"


def test_thousands_separator_passes():
    assert check(body="The population figure is 1,234.").status == "ok"


def test_interval_names_are_labels_not_numbers():
    assert check(body="The 10-90 and 25–75 intervals were checked.").status == "ok"


def test_digits_inside_a_facts_text_value_are_allowed():
    assert check(body="Region 12 had 2 evaluated cases.").status == "ok"


def test_digits_glued_to_a_word_are_not_numbers():
    assert check(body="The model chap_ewars_v2 was used.").status == "ok"


# ── numbers that fail ─────────────────────────────────────────────────────────

def test_percentage_conversion_is_caught_and_names_the_original():
    result = check(body="The model caught 83.3% of outbreaks.")
    assert result.status == "failed"
    assert result.problems == [
        "sections.0.body: 83.3 is not in the facts. It looks like 0.833 converted "
        "(do not round, convert or compute numbers)."
    ]


# The threshold quantile is 0.75; 0.5 is in the facts too, as the exceedance threshold.
POLICY_FACTS = {"outbreak_detection": {"alert_policy": {"quantile": 0.75, "exceedance_threshold": 0.5}}}


def percentile_check(body):
    reply = json.dumps({"summary": "Fine.", "sections": epidemiologist_sections(body)})
    return check_reply(reply, "epidemiologist", POLICY_FACTS)


@pytest.mark.parametrize("body", [
    "The threshold is the 75th percentile.", "A 75th-percentile threshold.", "Thresholds are the 75th percentiles.",
])
def test_the_threshold_quantile_may_be_named_as_a_percentile(body):
    assert percentile_check(body).status == "ok", percentile_check(body).problems


@pytest.mark.parametrize("body, number", [
    ("The threshold is the 90th percentile.", "90"),
    ("A 90th-percentile threshold.", "90"),
    ("The threshold is the 50th percentile.", "50"),  # 0.5 is in the facts, but it is not the quantile
    ("The threshold is the 90th Percentile.", "90"),  # a capital P
])
def test_any_other_percentile_is_caught(body, number):
    result = percentile_check(body)
    assert result.status == "failed"
    assert number in result.problems[0]


def test_75_as_a_plain_percentage_is_still_caught():
    result = check(body="The threshold is at 75%.")
    assert result.status == "failed"
    assert "looks like 0.75 converted" in result.problems[0]


def test_a_computed_number_is_caught():
    result = check(summary="There were 11 cases in total.")
    assert result.status == "failed"
    assert result.problems == ["summary: 11 does not appear in the facts."]


def test_rounded_number_is_caught():
    assert check(body="CRPS is about 44.6.").status == "failed"


def test_each_wrong_number_is_reported_once_per_field():
    result = check(body="It was 9 then 9 then 7.")
    assert len(result.problems) == 2  # 9 once, 7 once


def test_problem_names_the_field_and_never_quotes_the_text():
    result = check(summary="Vientiane saw 99 alerts.")
    assert "summary: 99 does not appear in the facts." in result.problems  # the name check reports Vientiane too
    assert "Vientiane" not in " ".join(result.problems)


# ── when it runs ──────────────────────────────────────────────────────────────

def test_facts_are_required():
    with pytest.raises(TypeError):
        check_reply("{}", "decision_maker")


def test_a_reply_that_fails_to_parse_is_reported_without_a_number_check():
    result = check_reply("not json", "epidemiologist", FACTS)
    assert result.status == "failed"
    assert "not valid JSON" in result.problems[0]


# ── real replies against the real Laos facts (needs chap-core installed) ──────

@pytest.fixture(scope="module")
def laos_facts(laos_evaluation):
    return build_evaluation_facts(laos_evaluation, "epidemiologist")


def test_real_3b_reply_sensitivity_as_a_percentage_now_matches_the_facts(laos_facts):
    # "catching 83.3% of outbreaks" was a conversion by the model; the facts now give
    # sensitivity_percent 83.3, so it is a copied number. The reply still fails, for
    # leaving out the baseline years.
    reply = (DATA / "qwen_epidemiologist.json").read_text()
    result = check_reply(reply, "epidemiologist", laos_facts)
    assert result.status == "failed"
    assert not [p for p in result.problems if "facts" in p and "baseline" not in p]


def test_real_claude_reply_passes_with_no_false_alarms(laos_facts):
    reply = (DATA / "claude_epidemiologist.json").read_text()
    result = check_reply(reply, "epidemiologist", laos_facts)
    assert result.status == "ok", result.problems


@pytest.mark.parametrize("text", [
    "The 10th to 90th percentile interval was checked.",
    "The 10—90 and 25/75 intervals were checked.",
])
def test_other_spellings_of_the_interval_names_are_not_numbers(text):
    assert check(body=text).status == "ok"


@pytest.mark.parametrize("text", [
    "The 80% band held the reported value as often as intended.",
    "The 80 % band and the 50% band were both too narrow.",
    "The 50 percent bands were checked.",
    "The 80%-band and the 80-percent band were checked.",
    "Coverage of the 80% and 50% bands was checked.",  # the prompts' own wording
    "The 80%/50% bands and the 80, 50% intervals were checked.",
    "The 80% prediction interval and the 50% range were checked.",
    "The 80% band (10th-90th percentile) was checked.",
    "The band from the 10th to the 90th percentile was checked.",
])
def test_the_band_names_are_labels_not_numbers(text):
    assert check(body=text).status == "ok"


@pytest.mark.parametrize("text", [
    "Coverage was 80%.",
    "80% of the 50 cases were outbreaks.",
    "Coverage was 80 or the 50% band.",  # a bare number before a band name is still a number
    "The 50% band coverage was 50, the 80% band was fine.",
    "Coverage was 80 or 50% band.",  # one band: a shared % needs the plural
])
def test_a_percentage_outside_a_band_name_is_still_a_number(text):
    assert check(body=text).status == "failed"


def test_an_ordinal_is_not_a_number():
    assert check(body="The 4th split and the 3rd and 14th horizons were used.").status == "ok"


def test_a_wrong_number_next_to_an_ordinal_is_still_caught():
    assert check(body="The 4th split had 99 cases.").status == "failed"


@pytest.mark.parametrize("text,status", [
    ("The 80% band held the reported value 83.3% of the time, against 80% intended.", "ok"),
    ("The 50% band was too wide. It held the reported value 83.3% of the time.", "ok"),  # label in the sentence before
    ("The model caught 80% of outbreaks, and the 80% band was too narrow.", "failed"),  # "band" is no label
    ("Coverage was well calibrated. The model caught 80% of outbreaks.", "failed"),  # own label wins over the one before
    ("Coverage of the 50% band was 83.3%, above the intended 50%.", "ok"),
    ("The 50% band (25th-75th percentile) covered 83.3% of the time.", "ok"),  # 75th is not the quantile here
    ("The model caught 83.3% of outbreaks, a sensitivity of 0.833.", "ok"),  # sensitivity_percent
    ("The model caught 80% of outbreaks.", "failed"),  # 80 is the 80% band's share, not sensitivity
    ("Overall bias: 41.2% of forecasts were above the truth.", "failed"),  # 0.412 converted by the model
])
def test_a_percentage_from_the_facts_counts_only_in_a_sentence_about_what_it_measures(laos_facts, text, status):
    reply = json.dumps({"summary": "Summary.", "sections": [
        {"heading": h, "body": text if h == "Band coverage" else "Text."}
        for h in ("Accuracy", "Calibration", "Band coverage", "Outbreak detection")]})
    result = check_reply(reply, "epidemiologist", laos_facts)
    number_problems = [p for p in result.problems if "facts" in p and "strategy" not in p]
    assert ("failed" if number_problems else "ok") == status, number_problems


@pytest.fixture(scope="module")
def lao_large_facts(lao_large_evaluation):
    """sensitivity_percent 60.0 and specificity_percent 33.2: both percentages exist."""
    return build_evaluation_facts(lao_large_evaluation, "epidemiologist")


@pytest.mark.parametrize("text,status", [
    # Baseline v2 (FINDINGS 21): qwen2.5:32b wrote this three times and it was a false alarm.
    ("It correctly identified 357 outbreaks out of 595 (60.0%), but raised 368 false alarms "
     "out of 551 non-outbreak periods.", "ok"),
    ("The system identified 60.0% of the outbreaks.", "ok"),
    ("357 outbreaks out of 595 (60.0%) got a signal, against 368 false alarms.", "ok"),
    ("It raised 368 false alarms (60.0%).", "failed"),  # 60.0 is sensitivity, not a false-alarm share
    ("It identified 33.2% of the outbreaks.", "failed"),  # 33.2 is specificity
])
def test_identified_and_outbreaks_out_of_are_about_sensitivity(lao_large_facts, text, status):
    reply = json.dumps({"summary": "Summary.", "sections": [
        {"heading": h, "body": text if h == "Outbreak detection" else "Text."}
        for h in ("Accuracy", "Calibration", "Band coverage", "Outbreak detection")]})
    result = check_reply(reply, "epidemiologist", lao_large_facts)
    number_problems = [p for p in result.problems if "facts" in p and "strategy" not in p]
    assert ("failed" if number_problems else "ok") == status, number_problems
