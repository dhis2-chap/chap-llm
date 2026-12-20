"""Tests for the reference group packs (evals/reference_packs.py)."""

import re

import pytest

import evals.reference_packs as reference_packs
from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.contracts.audience import SECTION_HEADINGS
from chap_llm.facts import build_evaluation_facts, evaluation
from chap_llm.facts.caveats import build_caveats
from evals.edge_cases import make_edge_cases
from tests.factories import make_result
from evals.inputs import INPUTS
from evals.reference_packs import AUDIENCES, main, render_pack

EDGE_CASES = ["no_outbreaks_unrated_accuracy", "few_without_outbreak_worse_ahead", "strong_but_few_outbreaks"]
UNJUDGED = {"unknown", "too_few_outbreaks", "too_few_non_outbreaks"}
SOURCE = "Public example data, not real surveillance results."

# The part of the facts sheet each top-level fact is shown in.
SECTIONS = {
    "metadata": "## Facts sheet",
    "accuracy": "### Accuracy",
    "calibration": "### Accuracy",
    "interval_coverage": "### Calibration",
    "horizons": "### Forecast horizon",
    "locations": "### Locations",
    "outbreak_detection": "### Outbreak detection",
    "alert_policy": "### Signal policy",
}


EDGE_NAMES = [f"edge_{case}" for case in EDGE_CASES]


@pytest.fixture(scope="module")
def results():
    out = {name: load_evaluation(path) for name, path in INPUTS.items()}
    for case, (_, result) in make_edge_cases(out["lao_large"]).items():
        out[f"edge_{case}"] = result
    return out


def pack(results, name, audience):
    return render_pack(name, audience, results[name], source=SOURCE)


def cases():
    """Every example and edge case, for every audience."""
    return [(name, audience) for name in [*INPUTS, *EDGE_NAMES] for audience in AUDIENCES]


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


def section(text, heading):
    """The text from a heading to the next heading."""
    start = text.index(heading + "\n") if heading + "\n" in text else text.index(heading)
    end = text.find("\n#", start + len(heading))
    return text[start:] if end == -1 else text[start:end]


def rows(text):
    """The cells of each table row, without the header and separator rows."""
    lines = [line for line in text.splitlines() if line.startswith("| ")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[1:]]


@pytest.mark.parametrize("name, audience", cases())
def test_every_fact_value_is_in_its_part_of_the_sheet(results, name, audience):
    text = pack(results, name, audience)
    for path, value in leaves(build_evaluation_facts(results[name], audience)):
        if path[0] in ("audience", "result_type", "caveats"):  # the title; caveats as sentences (next test)
            continue
        part = section(text, SECTIONS["alert_policy" if "alert_policy" in path else path[0]])
        if value is None:
            assert "not known" in part, path
        elif isinstance(value, str):  # codes are shown with spaces, names as given
            assert value in part or value.replace("_", " ") in part, path
        else:  # a whole number, not part of another one
            assert re.search(rf"(?<![\d.]){re.escape(str(value))}(?!\.?\d)", part), path


@pytest.mark.parametrize("name, audience", cases())
def test_the_sentences_added_by_code_are_the_ones_readers_see(results, name, audience):
    facts = build_evaluation_facts(results[name], audience)
    added = section(pack(results, name, audience), "## Added by code")
    for caveat in build_caveats(facts["caveats"], audience, facts["outbreak_detection"]["alert_policy"]):
        assert f"- {caveat.text}" in added


def test_the_rules_show_the_current_thresholds(results, monkeypatch):
    monkeypatch.setattr(evaluation.t, "SENSITIVITY_HIGH", 0.77)
    monkeypatch.setattr(evaluation.t, "CRPS_NORM_MODERATE_ERROR", 0.66)
    text = pack(results, "lao_large", "district_health_officer")
    assert "At least 0.77 = high" in text
    assert "below 0.66 = moderate" in text


@pytest.mark.parametrize("name", [*INPUTS, *EDGE_NAMES])
def test_the_decision_maker_pack_has_no_counts_or_metric_numbers(results, name):
    sheet = section(pack(results, name, "decision_maker"), "## Facts sheet")
    sheet += section(pack(results, name, "decision_maker"), "### Outbreak detection")
    for cells in rows(sheet):
        assert cells[0] not in ("Outbreaks", "Signals raised", "Places and periods checked")
        if cells[0] in ("Sensitivity", "Specificity"):  # the meaning may name a rule's minimum, not a count
            assert not re.search(r"\d", cells[1]) and not re.search(r"\d+ of \d+", cells[2]), cells
    for word in ("checked", "Caught", "CRPS", "MAE", "interval"):
        assert word not in sheet


def test_the_district_health_officer_card_names_the_rates_and_the_percentage_rule(results):
    card = section(pack(results, "lao_large", "district_health_officer"), "## Reader card")
    assert "sensitivity and specificity" in card
    assert "never as percentages" in card


@pytest.mark.parametrize("name, audience", cases())
def test_a_status_that_cannot_be_judged_says_so(results, name, audience):
    for line in pack(results, name, audience).splitlines():
        if line.startswith("|") and any(code.replace("_", " ") in line for code in UNJUDGED):
            assert "cannot be judged" in line, line


def test_an_unknown_specificity_says_why(results):
    """Every place and period in the small example had an outbreak."""
    text = pack(results, "laos_small", "district_health_officer")
    row = next(cells for cells in rows(section(text, "### Outbreak detection")) if cells[0] == "Specificity")
    assert "cannot be judged" in row[1]
    assert "no places and periods without an outbreak" in row[2]


@pytest.mark.parametrize("name, audience", cases())
def test_the_feedback_table_lists_the_labels_in_the_pack(results, name, audience):
    facts = build_evaluation_facts(results[name], audience)
    feedback = section(pack(results, name, audience), "### D. Feedback on the facts")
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
    table = rows(feedback)
    assert len(table) == len(labels)
    for cells, label in zip(table, labels):
        assert label.replace("_", " ") in cells[0]


@pytest.mark.parametrize("audience", AUDIENCES)
def test_the_form_uses_the_headings_of_the_audiences_output(results, audience):
    form = section(pack(results, "lao_large", audience), "### C. Model answer")
    bold = [line.split("**")[1] for line in form.splitlines() if line.startswith("**")]
    assert bold == ["Summary", *SECTION_HEADINGS["evaluation"][audience]]


def test_the_pack_says_where_its_data_comes_from(results):
    text = render_pack("lao_large", "decision_maker", results["lao_large"], source="Made-up data.")
    assert "Made-up data." in text
    assert "public example data" not in text


def test_the_version_changes_with_a_rule_even_when_no_label_changes(results, monkeypatch):
    before = pack(results, "lao_large", "district_health_officer")
    version = re.search(r"Version `(\w+)`", before).group(1)
    assert len(version) == 8
    monkeypatch.setattr(evaluation.t, "SENSITIVITY_HIGH", 0.77)  # sensitivity 0.6 stays moderate
    after = pack(results, "lao_large", "district_health_officer")
    assert section(after, "### D. Feedback on the facts") == section(before, "### D. Feedback on the facts")
    assert re.search(r"Version `(\w+)`", after).group(1) != version


def test_main_writes_one_pack_per_example_and_edge_case_and_audience(tmp_path):
    main(["--out", str(tmp_path)])
    written = sorted(path.name for path in tmp_path.iterdir())
    examples = [f"pack_{name}_{audience}.md" for name in INPUTS for audience in AUDIENCES]
    edges = [f"pack_edge_{case}_{audience}.md" for case in EDGE_CASES for audience in AUDIENCES]
    assert written == sorted(examples + edges)
    edge_pack = (tmp_path / f"pack_edge_{EDGE_CASES[0]}_decision_maker.md").read_text()
    assert "changed by hand to show" in edge_pack


def test_main_stops_on_data_that_is_not_an_approved_example(tmp_path, monkeypatch):
    other = tmp_path / "country.nc"
    other.write_bytes(b"not on the list")
    monkeypatch.setattr(reference_packs, "INPUTS", {"country": other})
    with pytest.raises(SystemExit, match="approved"):
        main(["--out", str(tmp_path / "packs")])
    assert not (tmp_path / "packs").exists()


def test_main_removes_packs_it_did_not_write(tmp_path):
    """A pack from a renamed or removed case must not stay next to the current ones."""
    stale = tmp_path / "pack_edge_old_case_decision_maker.md"
    stale.write_text("old")
    notes = tmp_path / "notes.md"
    notes.write_text("keep")
    main(["--out", str(tmp_path)])
    assert not stale.exists()
    assert notes.exists()


def test_every_label_the_classifiers_give_has_a_meaning():
    labels = {evaluation.classify_error(x) for x in (None, 0.0, 0.45, 0.9)}
    labels |= {evaluation.classify_bias(x) for x in (None, 0.1, 0.5, 0.9)}
    labels |= {evaluation.classify_coverage(x, 0.8) for x in (None, 0.5, 0.8, 1.0)}
    labels |= {
        evaluation.classify_horizon_trend(make_result(horizons=horizons).per_horizon)
        for horizons in (((1, 10.0),), ((1, 10.0), (3, 10.0)), ((1, 10.0), (3, 20.0)))
    }
    assert labels <= set(reference_packs.MEANINGS)
