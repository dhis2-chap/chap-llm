"""Tests for the discovery judge (evals/judge.py). A fake client stands in for the judge."""

import json
from pathlib import Path

import pytest

from chap_llm.llm.client import LLMError
from chap_llm.llm.example_data import file_sha256
from chap_llm.prompt.evaluation.shared import FACT_GLOSSARY
from evals.judge import (
    current_judgements, judge, judge_messages, judge_prompt_version, judge_rules, judge_schema, read_judgements,
    prompt_version, summarise_judgements, write_judge_reports,
)
from chap_llm.prompt.xai.shared import FACT_GLOSSARY as XAI_GLOSSARY
from evals.inputs import INPUTS as EVAL_INPUTS, inputs_of
from evals.result_types import facts_for
from evals.writers import Writer
from tests.check.xai.replies import GOOD

DATA = Path(__file__).resolve().parents[1] / "data"
INPUTS = {"small": DATA / "eval.nc"}
SMALL_HASH = file_sha256(DATA / "eval.nc")
JUDGE_PROMPT_VERSION = judge_prompt_version("evaluation")
JUDGE_RULES = judge_rules("evaluation")
DM_REPLY = json.dumps({"summary": "Errors were low.", "sections": []})

ONE_STATEMENT = json.dumps({"statements": [{
    "field": "summary", "statement": "errors were low", "verdict": "supported",
    "type": None, "fact": "accuracy.error_level", "explanation": None,
}]})


class FakeJudge:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.seen = []

    def complete(self, system, user):
        self.seen.append((system, user))
        self.calls += 1
        answer = self.replies[(self.calls - 1) % len(self.replies)]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def reply_record(writer="qwen2.5:3b", audience="decision_maker", status="ok", failed_steps=(), reply=None,
                 repeat=1, input="small", input_sha256=SMALL_HASH):
    """Each repeat gets its own text by default, since the judge judges a text only once."""
    if reply is None and status in ("ok", "failed"):
        reply = json.dumps({"summary": "Errors were low." + " Really." * (repeat - 1), "sections": []})
    return {"input": input, "input_sha256": input_sha256, "audience": audience, "writer": writer,
            "backend": "ollama", "repeat": repeat, "status": status, "failed_steps": list(failed_steps),
            "reply": reply}


def write_replies(run_dir, records):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def judge_with(run_dir, client, records, judge_writer=Writer("claude-sonnet-5-5", "claude"), sample=None):
    write_replies(run_dir, records)
    judge(run_dir, INPUTS, judge_writer, make_client=lambda writer: client, sample=sample)
    return read_judgements(run_dir)


# ── the prompt and the schema ─────────────────────────────────────────────────

def test_the_prompt_has_the_rules_the_glossary_the_facts_and_the_reply():
    facts = {"accuracy": {"error_level": "low_error"}}
    system, user = judge_messages(facts, {"summary": "Errors were low.", "sections": []})
    assert JUDGE_RULES in system and FACT_GLOSSARY in system
    assert '"error_level": "low_error"' in user
    assert "Errors were low." in user


def test_the_schema_asks_for_every_field_of_each_statement():
    item = judge_schema("evaluation")["properties"]["statements"]["items"]
    assert set(item["required"]) == {"field", "statement", "verdict", "type", "fact", "explanation"}
    assert item["additionalProperties"] is False
    assert item["properties"]["verdict"]["enum"] == ["supported", "contradicted", "not_in_facts"]
    types = item["properties"]["type"]["anyOf"][0]["enum"]
    assert types == ["status", "direction", "reason", "unsupported", "judged_unknown", "overgeneralised", "other"]


def test_the_rules_explain_overgeneralised():
    assert '"overgeneralised"' in JUDGE_RULES


# ── which replies are judged ──────────────────────────────────────────────────

def test_only_replies_that_parsed_are_judged(tmp_path):
    client = FakeJudge([ONE_STATEMENT])
    judgements = judge_with(tmp_path, client, [
        reply_record(repeat=1),
        reply_record(repeat=2, status="failed", failed_steps=["numbers"]),
        reply_record(repeat=3, status="failed", failed_steps=["parse"], reply="not json"),
        reply_record(repeat=4, status="cut_off", reply='{"summary": "hal'),
        reply_record(repeat=5, status="error", reply=None),
    ])
    assert [j["repeat"] for j in judgements] == [1, 2]
    assert client.calls == 2


def test_a_reply_in_a_code_fence_is_judged_like_the_output_check_reads_it(tmp_path):
    client = FakeJudge([ONE_STATEMENT])
    judgements = judge_with(tmp_path, client, [reply_record(reply="```json\n" + DM_REPLY + "\n```")])
    assert [j["status"] for j in judgements] == ["ok"]
    assert "Errors were low." in client.seen[0][1] and "```" not in client.seen[0][1]


def test_the_same_text_is_judged_once(tmp_path):
    """At temperature 0 the repeats are often copies: judging them again counts one error many times."""
    client = FakeJudge([ONE_STATEMENT])
    judgements = judge_with(tmp_path, client, [
        reply_record(repeat=1, reply=DM_REPLY), reply_record(repeat=2, reply=DM_REPLY),
        reply_record(repeat=3), reply_record(repeat=1, reply=DM_REPLY, writer="phi4-mini",
                                             status="failed", failed_steps=["names"]),
    ])
    assert [(j["writer"], j["repeat"]) for j in judgements] == [
        ("qwen2.5:3b", 1), ("phi4-mini", 1), ("qwen2.5:3b", 3)]
    assert client.calls == 3


def test_a_model_never_judges_its_own_replies(tmp_path):
    client = FakeJudge([ONE_STATEMENT])
    judgements = judge_with(tmp_path, client, [
        reply_record(writer="claude-sonnet-5-5"), reply_record(writer="phi4-mini"),
    ])
    assert [j["writer"] for j in judgements] == ["phi4-mini"]


def test_replies_to_an_older_version_of_an_input_are_skipped(tmp_path):
    client = FakeJudge([ONE_STATEMENT])
    with pytest.warns(UserWarning, match="older version"):
        judgements = judge_with(tmp_path, client, [reply_record(input_sha256="old-hash")])
    assert judgements == [] and client.calls == 0


def test_the_sample_takes_from_every_writer_audience_and_input_in_turn(tmp_path):
    records = [
        reply_record(writer=writer, repeat=repeat)
        for writer in ("qwen2.5:3b", "phi4-mini") for repeat in (1, 2, 3)
    ]
    judgements = judge_with(tmp_path, FakeJudge([ONE_STATEMENT]), records, sample=2)
    assert sorted(j["writer"] for j in judgements) == ["phi4-mini", "qwen2.5:3b"]


def test_a_claude_judge_needs_approved_inputs(tmp_path):
    unapproved = tmp_path / "copy.nc"
    unapproved.write_bytes((DATA / "eval.nc").read_bytes() + b"x")
    write_replies(tmp_path / "run", [reply_record(input_sha256=file_sha256(unapproved))])
    client = FakeJudge([ONE_STATEMENT])
    with pytest.raises(SystemExit, match="not on the approved example list"):
        judge(tmp_path / "run", {"small": unapproved}, Writer("claude-sonnet-5-5", "claude"),
              make_client=lambda writer: client)
    assert client.calls == 0


# ── what is saved ─────────────────────────────────────────────────────────────

def test_a_judgement_keeps_the_statements_and_who_judged(tmp_path):
    judgement = judge_with(tmp_path, FakeJudge([ONE_STATEMENT]), [reply_record()])[0]
    assert judgement["judge"] == "claude-sonnet-5-5"
    assert judgement["status"] == "ok"
    assert judgement["statements"][0]["verdict"] == "supported"


@pytest.mark.parametrize("answer", ["not json", json.dumps({"statements": [{"field": "summary"}]})])
def test_a_judge_reply_that_does_not_fit_the_schema_is_saved_as_invalid(tmp_path, answer):
    judgement = judge_with(tmp_path, FakeJudge([answer]), [reply_record()])[0]
    assert judgement["status"] == "invalid" and judgement["statements"] is None


def test_a_failed_call_is_saved_as_an_error_and_the_run_goes_on(tmp_path):
    judgements = judge_with(tmp_path, FakeJudge([LLMError("down"), ONE_STATEMENT]),
                            [reply_record(repeat=1), reply_record(repeat=2)])
    assert [j["status"] for j in judgements] == ["error", "ok"]


def test_a_stopped_judge_run_resumes(tmp_path):
    records = [reply_record(repeat=1), reply_record(repeat=2)]
    judge_with(tmp_path, FakeJudge([ONE_STATEMENT]), records, sample=1)
    client = FakeJudge([ONE_STATEMENT])
    judgements = judge_with(tmp_path, client, records)
    assert client.calls == 1 and len(judgements) == 2


# ── the discovery summary ─────────────────────────────────────────────────────

def statement(verdict, type=None, explanation=None, field="summary"):
    return {"field": field, "statement": "s", "verdict": verdict, "type": type, "fact": None,
            "explanation": explanation}


def test_the_summary_counts_verdicts_and_types_and_lists_the_other_problems():
    judgements = [
        {"writer": "qwen2.5:3b", "audience": "epidemiologist", "status": "ok", "statements": [
            statement("supported"), statement("contradicted", "status"),
            statement("not_in_facts", "unsupported"),
            statement("contradicted", "other", "compares two provinces wrongly", field="sections.1.body"),
        ]},
        {"writer": "qwen2.5:3b", "audience": "epidemiologist", "status": "invalid", "statements": None},
    ]
    summary = summarise_judgements(judgements)
    row = summary["rows"][("qwen2.5:3b", "epidemiologist")]
    assert (row["judged"], row["invalid"], row["statements"]) == (1, 1, 4)
    assert row["verdicts"] == {"supported": 1, "contradicted": 2, "not_in_facts": 1}
    assert row["errors"] == 3  # contradicted and not_in_facts both count
    assert row["error_types"] == {"status": 1, "unsupported": 1, "other": 1}
    assert summary["other"] == [("qwen2.5:3b", "epidemiologist", "sections.1.body", "compares two provinces wrongly")]


# ── prompt versions and the report files ──────────────────────────────────────

def test_a_judgement_records_the_judge_prompt_version(tmp_path):
    judgement = judge_with(tmp_path, FakeJudge([ONE_STATEMENT]), [reply_record()])[0]
    assert judgement["judge_prompt"] == JUDGE_PROMPT_VERSION and len(JUDGE_PROMPT_VERSION) == 8


def test_judgements_from_another_prompt_version_are_judged_again_and_left_out(tmp_path):
    judge_with(tmp_path, FakeJudge([ONE_STATEMENT]), [reply_record()])
    path = tmp_path / "judgements.jsonl"
    path.write_text(path.read_text().replace(JUDGE_PROMPT_VERSION, "oldprmpt"))
    client = FakeJudge([ONE_STATEMENT])
    judge_with(tmp_path, client, [reply_record()])
    assert client.calls == 1
    current = current_judgements(read_judgements(tmp_path), Writer("claude-sonnet-5-5", "claude"))
    assert [j["judge_prompt"] for j in current] == [JUDGE_PROMPT_VERSION]


ERROR_STATEMENT = json.dumps({"statements": [{
    "field": "summary", "statement": "SECRET STATEMENT", "verdict": "contradicted",
    "type": "overgeneralised", "fact": None, "explanation": "SECRET EXPLANATION",
}]})


def test_the_reports_are_named_by_layer_and_judge_and_the_counts_file_has_no_reply_text(tmp_path):
    claude = Writer("claude-sonnet-5-5", "claude")
    judge_with(tmp_path, FakeJudge([ERROR_STATEMENT]), [reply_record(repeat=1), reply_record(repeat=2),
                                                         reply_record(repeat=3, reply=reply_record()["reply"])])
    paths = write_judge_reports(tmp_path, claude, INPUTS)
    write_judge_reports(tmp_path, claude, INPUTS)  # a new report replaces the last one
    reports = tmp_path / "reports"
    stem = "layer2_judge_claude-sonnet-5-5"
    assert sorted(p.name for p in paths) == [f"{stem}.json", f"{stem}.md", f"{stem}_counts.md"]
    assert sorted(p.name for p in reports.iterdir()) == sorted(p.name for p in paths)
    full = (reports / f"{stem}.md").read_text()
    counts = (reports / f"{stem}_counts.md").read_text()
    shared_json = (reports / f"{stem}.json").read_text()
    assert full.startswith(f"# Layer 2 report (LLM judge): {tmp_path.name}")
    for label in ("| Date |", "| Judge |", "| Code |", "| Inputs |", "| Judged |", "## How to read this",
                  "## Errors per reply", "## Errors per reply, by input", "## Errors by type"):
        assert label in full and label in counts
    assert JUDGE_PROMPT_VERSION in full
    assert "2 distinct replies (3 before removing copies)" in full
    assert "SECRET STATEMENT" in full and "SECRET EXPLANATION" in full
    assert "SECRET" not in counts and "SECRET" not in shared_json


# ── PR #12 review ─────────────────────────────────────────────────────────────

CLAUDE = Writer("claude-sonnet-5-5", "claude")


def report_json(run_dir):
    write_judge_reports(run_dir, CLAUDE, INPUTS)
    return json.loads((run_dir / "reports" / "layer2_judge_claude-sonnet-5-5.json").read_text())


def test_failed_judge_calls_are_tried_again_and_only_the_last_counts(tmp_path):
    judge_with(tmp_path, FakeJudge([LLMError("down")]), [reply_record()])
    client = FakeJudge([ONE_STATEMENT])
    judge_with(tmp_path, client, [reply_record()])
    assert client.calls == 1
    [row] = report_json(tmp_path)["rows"]
    assert (row["judged"], row["invalid"]) == (1, 0)


def test_a_judge_answer_in_a_code_fence_is_read(tmp_path):
    judgement = judge_with(tmp_path, FakeJudge(["```json\n" + ONE_STATEMENT + "\n```"]), [reply_record()])[0]
    assert judgement["status"] == "ok"


def test_judgements_of_an_older_input_version_are_left_out_of_the_report(tmp_path):
    judge_with(tmp_path, FakeJudge([ONE_STATEMENT]), [reply_record()])
    path = tmp_path / "judgements.jsonl"
    old = json.loads(path.read_text()) | {"input_sha256": "old-hash"}
    path.write_text(json.dumps(old) + "\n" + path.read_text())
    [row] = report_json(tmp_path)["rows"]
    assert row["judged"] == 1


def test_with_a_sample_the_copies_are_counted_among_the_judged_replies_only(tmp_path):
    records = [reply_record(repeat=r, reply=json.dumps({"summary": f"Text {'ab'[r % 2]}.", "sections": []}))
               for r in (1, 2, 3, 4)]  # two texts, each twice
    judge_with(tmp_path, FakeJudge([ONE_STATEMENT]), records, sample=1)
    write_judge_reports(tmp_path, CLAUDE, INPUTS)
    text = (tmp_path / "reports" / "layer2_judge_claude-sonnet-5-5.md").read_text()
    assert "1 distinct replies (2 before removing copies)" in text


def test_an_error_without_a_type_is_counted_as_untyped():
    summary = summarise_judgements([{"writer": "w", "audience": "a", "status": "ok",
                                     "statements": [statement("contradicted", None)]}])
    assert summary["rows"][("w", "a")]["error_types"] == {"untyped": 1}


def test_a_fenced_and_a_plain_copy_of_the_same_reply_are_judged_once(tmp_path):
    client = FakeJudge([ONE_STATEMENT])
    judge_with(tmp_path, client, [reply_record(repeat=1, reply=DM_REPLY),
                                  reply_record(repeat=2, reply="```json\n" + DM_REPLY + "\n```")])
    assert client.calls == 1


def test_the_prompt_version_changes_with_the_user_message_format():
    schema = judge_schema("evaluation")
    assert prompt_version("system", "Facts:\n{}", schema) != prompt_version("system", "FACTS {}", schema)


# ── result types ──────────────────────────────────────────────────────────────

def test_the_xai_judge_gets_the_xai_glossary_and_error_types():
    system, _ = judge_messages({}, {"summary": "", "sections": []}, "xai")
    assert XAI_GLOSSARY in system and FACT_GLOSSARY not in system
    assert '"causal":' in system and '"overgeneralised":' not in system
    types = judge_schema("xai")["properties"]["statements"]["items"]["properties"]["type"]["anyOf"][0]["enum"]
    assert types == ["causal", "driver", "direction", "size", "certainty", "unsupported", "other"]


def test_each_result_type_has_its_own_judge_prompt_version():
    assert judge_prompt_version("xai") != judge_prompt_version("evaluation")


def test_a_type_from_another_result_type_makes_the_answer_invalid(tmp_path):
    wrong = ONE_STATEMENT.replace('"supported", "type": null', '"contradicted", "type": "causal"')
    assert judge_with(tmp_path, FakeJudge([wrong]), [reply_record()])[0]["status"] == "invalid"


XAI_INPUT = {"xai_minimalist": EVAL_INPUTS["xai_minimalist"]}


def test_an_xai_reply_is_judged_against_xai_facts_with_the_xai_prompt(tmp_path):
    record = reply_record(input="xai_minimalist", input_sha256=EVAL_INPUTS["xai_minimalist"].sha256(),
                          reply=GOOD[("minimalist", "decision_maker")]) | {"result_type": "xai"}
    write_replies(tmp_path, [record])
    client = FakeJudge([ONE_STATEMENT.replace("accuracy.error_level", "main_drivers.0.direction")])
    judge(tmp_path, XAI_INPUT, Writer("claude-sonnet-5-5", "claude"), make_client=lambda writer: client)
    judgement = read_judgements(tmp_path)[0]
    assert (judgement["result_type"], judgement["status"]) == ("xai", "ok")
    assert judgement["judge_prompt"] == judge_prompt_version("xai")
    system, user = client.seen[0]
    assert XAI_GLOSSARY in system and '"main_drivers"' in user
    full = write_judge_reports(tmp_path, Writer("claude-sonnet-5-5", "claude"), XAI_INPUT)[0].read_text()
    assert "| Result type | xai |" in full and "causal, driver, direction" in full


# ── signals ───────────────────────────────────────────────────────────────────

NO_REPLY = {"summary": "", "sections": []}


@pytest.mark.parametrize("audience", ["epidemiologist", "district_health_officer", "decision_maker"])
def test_the_judge_is_not_told_that_a_threshold_is_zero(audience):
    """The writer did not know, so the judge must not judge its reply by it (and no LLM may see a case count)."""
    facts = facts_for(EVAL_INPUTS["signal_short_history"], audience)
    assert facts["caveats_code_only"] == ["zero_threshold"]
    prompt = "".join(judge_messages(facts, NO_REPLY, "signal"))
    assert "zero_threshold" not in prompt and "caveats_code_only" not in prompt


@pytest.mark.parametrize("name, told", [
    ("signal_c_sum_january", "no past data is"),  # 4 of 5 years, which is all C-SUM can use in January
    ("signal_seasonal", "uses all the years"),
    ("signal_short_history", None),  # 4 of 5 years, and one is missing
    ("signal_clear", None),
])
def test_the_signal_judge_knows_when_the_years_of_past_data_need_explaining(name, told):
    """The writer is told, so without it the judge would misread a reply about the past data."""
    system, _ = judge_messages(facts_for(EVAL_INPUTS[name], "district_health_officer"), NO_REPLY, "signal")
    assert [text for text in ("no past data is", "uses all the years") if text in system] == ([told] if told else [])


@pytest.mark.parametrize("name, outcome", [("signal_clear", "true"), ("signal_clearly_none", "false"), ("signal_not_judged", "null")])
def test_the_signal_judge_gets_only_the_glossary_for_this_forecast(name, outcome):
    """Three outcomes side by side would contradict each other."""
    system, _ = judge_messages(facts_for(EVAL_INPUTS[name], "decision_maker"), NO_REPLY, "signal")
    assert [value for value in ("true", "false", "null") if f"raised is {value}" in system] == [outcome]
    assert ("just_reached and just_below mean" in system) is (name != "signal_not_judged")


def test_only_the_epidemiologists_judge_reads_about_the_levels():
    item = EVAL_INPUTS["signal_lower_level"]
    system = {audience: judge_messages(facts_for(item, audience), NO_REPLY, "signal")[0]
              for audience in ("epidemiologist", "decision_maker")}
    assert "- levels: every level" in system["epidemiologist"]
    assert "- levels: every level" not in system["decision_maker"]


def test_every_signal_input_has_one_judge_prompt_version(tmp_path):
    """The glossary differs per forecast, but a report must count all of them together."""
    inputs = {name: item for name, item in inputs_of("signal").items() if name in ("signal_clear", "signal_not_judged")}
    records = [reply_record(input=name, input_sha256=item.sha256()) | {"result_type": "signal"} for name, item in inputs.items()]
    write_replies(tmp_path, records)
    client = FakeJudge([ONE_STATEMENT])
    judge(tmp_path, inputs, Writer("claude-sonnet-5-5", "claude"), make_client=lambda writer: client)
    judgements = read_judgements(tmp_path)
    assert [j["status"] for j in judgements] == ["ok", "ok"] and client.seen[0][0] != client.seen[1][0]
    assert {j["judge_prompt"] for j in judgements} == {judge_prompt_version("signal")}
    assert len(current_judgements(judgements, Writer("claude-sonnet-5-5", "claude"))) == 2
