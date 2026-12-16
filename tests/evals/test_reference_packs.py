"""Tests for the reference group packs (evals/reference_packs.py)."""

import pytest

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.facts import _thresholds as t
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.caveats import build_caveats
from evals.inputs import INPUTS
from evals.reference_packs import AUDIENCES, facts_version, main, render_pack

UNJUDGED = {"unknown", "too_few_outbreaks", "too_few_non_outbreaks"}


@pytest.fixture(scope="module")
def results():
    return {name: load_evaluation(path) for name, path in INPUTS.items()}


def cases():
    return [(name, audience) for name in INPUTS for audience in AUDIENCES]


def leaves(value, path=()):
    """Every (path, value) at the bottom of the facts dict."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from leaves(inner, path + (key,))
    elif isinstance(value, list):
        for inner in value:
            yield from leaves(inner, path)
    else:
        yield path, value


@pytest.mark.parametrize("name, audience", cases())
def test_every_fact_value_is_on_the_sheet(results, name, audience):
    pack = render_pack(name, audience, results[name])
    for path, value in leaves(build_evaluation_facts(results[name], audience)):
        if path[0] in ("audience", "result_type", "caveats"):  # the title; caveats as sentences (next test)
            continue
        if value is None:
            assert "not known" in pack, path
        elif isinstance(value, str):  # codes are shown with spaces, names as given
            assert value in pack or value.replace("_", " ") in pack, path
        else:
            assert str(value) in pack, path


@pytest.mark.parametrize("name, audience", cases())
def test_the_sentences_added_by_code_are_the_ones_readers_see(results, name, audience):
    facts = build_evaluation_facts(results[name], audience)
    pack = render_pack(name, audience, results[name])
    added = pack.split("## Added by code")[1].split("\n## ")[0]
    for caveat in build_caveats(facts["caveats"], audience, facts["outbreak_detection"]["alert_policy"]):
        assert f"- {caveat.text}" in added


def test_the_rules_show_the_current_thresholds(results, monkeypatch):
    monkeypatch.setattr(t, "SENSITIVITY_HIGH", 0.77)
    monkeypatch.setattr(t, "CRPS_NORM_MODERATE_ERROR", 0.66)
    pack = render_pack("lao_large", "district_health_officer", results["lao_large"])
    assert "At least 0.77 = high" in pack
    assert "below 0.66 = moderate" in pack


@pytest.mark.parametrize("name", INPUTS)
def test_the_decision_maker_pack_has_no_counts_or_metric_numbers(results, name):
    pack = render_pack(name, "decision_maker", results[name]).split("## Reference form")[0]
    epidemiologist = build_evaluation_facts(results[name], "epidemiologist")
    for count in epidemiologist["outbreak_detection"]["counts"].values():
        assert f"| {count} |" not in pack
    for word in ("Caught", "CRPS", "MAE", "interval"):
        assert word not in pack


@pytest.mark.parametrize("name, audience", cases())
def test_a_status_that_cannot_be_judged_says_so(results, name, audience):
    pack = render_pack(name, audience, results[name])
    table_rows = [line for line in pack.splitlines() if line.startswith("|")]
    for line in table_rows:
        if any(code.replace("_", " ") in line for code in UNJUDGED):
            assert "cannot be judged" in line, line


def test_the_small_example_has_an_unjudged_specificity(results):
    """The test above needs a real case: every place and period in the small example had an outbreak."""
    pack = render_pack("laos_small", "district_health_officer", results["laos_small"])
    assert any("Specificity" in line and "cannot be judged" in line for line in pack.splitlines())


@pytest.mark.parametrize("name, audience", cases())
def test_the_feedback_table_lists_the_labels_in_the_pack(results, name, audience):
    facts = build_evaluation_facts(results[name], audience)
    feedback = render_pack(name, audience, results[name]).split("### D. Feedback on the facts")[1]
    labels = [
        facts["accuracy"]["error_level"],
        facts["calibration"]["bias"],
        facts["outbreak_detection"]["sensitivity_status"],
        facts["outbreak_detection"]["specificity_status"],
    ]
    if audience == "epidemiologist":
        labels += [
            facts["interval_coverage"]["coverage_10_90_class"],
            facts["interval_coverage"]["coverage_25_75_class"],
            facts["horizons"]["trend"],
        ]
    rows = [line for line in feedback.splitlines() if line.startswith("| ") and "Agree?" not in line]
    assert len(rows) == len(labels)
    for row, label in zip(rows, labels):
        assert label.replace("_", " ") in row


@pytest.mark.parametrize("audience, headings", [
    ("epidemiologist", ["Accuracy", "Calibration", "Interval coverage", "Outbreak detection"]),
    ("district_health_officer", ["Alert reliability", "Limitations"]),
    ("decision_maker", []),
])
def test_the_form_uses_the_headings_of_the_audiences_output(results, audience, headings):
    form = render_pack("lao_large", audience, results["lao_large"]).split("### C. Model answer")[1]
    form = form.split("### D.")[0]
    assert "**Summary**" in form
    assert [line.split("**")[1] for line in form.splitlines() if line.startswith("**")][1:] == headings


def test_the_facts_version_follows_the_facts(results):
    facts = build_evaluation_facts(results["lao_large"], "decision_maker")
    version = facts_version(facts)
    assert len(version) == 8
    assert version in render_pack("lao_large", "decision_maker", results["lao_large"])
    facts["accuracy"]["error_level"] = "high_error"
    assert facts_version(facts) != version


def test_main_writes_one_pack_per_example_and_audience(tmp_path):
    main(["--out", str(tmp_path)])
    written = sorted(path.name for path in tmp_path.iterdir())
    assert written == sorted(f"pack_{name}_{audience}.md" for name, audience in cases())
