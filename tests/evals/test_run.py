"""Tests for the eval runner (evals/run.py). A fake client stands in for the LLM: no network."""

import json
import shutil
from pathlib import Path

import pytest

from chap_llm.llm.client import EmptyReply, LLMError, ReplyCutOff
from evals.inputs import INPUTS
from evals.result_types import Input, facts_for
from chap_llm.prompt.builder import SYSTEM_PROMPTS
from evals.run import main, read_records, run, writer_prompt_version
from tests.check.xai.replies import GOOD
from tests.test_signal_pipeline import correct_reply
from evals.writers import Writer, parse_writers, writer_config

DATA = Path(__file__).resolve().parents[1] / "data"
SMALL = {"small": DATA / "eval.nc"}
OK_DECISION_MAKER = json.dumps({"summary": "Fine.", "sections": []})


class FakeClient:
    """Returns the given replies in turn. An exception in the list is raised instead."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        answer = self.replies[(self.calls - 1) % len(self.replies)]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def run_with(tmp_path, client, inputs=SMALL, audiences=("decision_maker",), writers=(Writer("fake"),), repeats=1):
    run(tmp_path, inputs, list(audiences), list(writers), repeats, make_client=lambda writer, audience: client)
    return read_records(tmp_path)


# ── what is run and saved ─────────────────────────────────────────────────────

def test_one_record_per_input_audience_writer_and_repeat(tmp_path):
    records = run_with(
        tmp_path, FakeClient([OK_DECISION_MAKER]),
        audiences=("decision_maker", "epidemiologist"), writers=(Writer("a"), Writer("b")), repeats=2,
    )
    keys = {(r["input"], r["audience"], r["writer"], r["repeat"]) for r in records}
    assert len(records) == len(keys) == 2 * 2 * 2


def test_a_record_has_the_input_hash_the_settings_and_the_time(tmp_path):
    record = run_with(tmp_path, FakeClient([OK_DECISION_MAKER]))[0]
    assert len(record["input_sha256"]) == 64
    assert record["temperature"] == 0.0
    assert record["constrained_json"] is False
    assert isinstance(record["duration_ms"], int)


def test_a_reply_that_passes_and_one_that_fails_are_recorded_with_their_steps(tmp_path):
    records = run_with(tmp_path, FakeClient([OK_DECISION_MAKER, "not json"]), repeats=2)
    assert [(r["status"], r["failed_steps"]) for r in records] == [("ok", []), ("failed", ["parse"])]
    assert records[1]["problems"]
    assert records[0]["reply"] == OK_DECISION_MAKER


def test_a_cut_off_reply_is_saved_with_its_text(tmp_path):
    cut = ReplyCutOff("The reply was cut off.", partial_reply='{"summary": "half')
    record = run_with(tmp_path, FakeClient([cut]))[0]
    assert record["status"] == "cut_off"
    assert record["reply"] == '{"summary": "half'


def test_a_cut_off_reply_without_text_is_saved_as_none(tmp_path):
    record = run_with(tmp_path, FakeClient([ReplyCutOff("The reply was cut off.", partial_reply=None)]))[0]
    assert record["status"] == "cut_off" and record["reply"] is None


def test_an_llm_error_is_recorded_and_the_run_goes_on(tmp_path):
    records = run_with(tmp_path, FakeClient([LLMError("The LLM server is down."), OK_DECISION_MAKER]), repeats=2)
    assert [r["status"] for r in records] == ["error", "ok"]
    assert records[0]["error"] == "The LLM server is down."
    assert records[0]["reply"] is None


def test_an_empty_reply_is_recorded_as_the_models_failure_not_an_error(tmp_path):
    record = run_with(tmp_path, FakeClient([EmptyReply("The LLM server returned an empty reply.")]))[0]
    assert record["status"] == "empty" and record["reply"] is None


def test_the_time_is_the_model_call_only_not_the_check(tmp_path, monkeypatch):
    import time
    import evals.run

    real_check = evals.run.check_reply

    def slow_check(*args, **kwargs):
        time.sleep(0.3)
        return real_check(*args, **kwargs)

    monkeypatch.setattr(evals.run, "check_reply", slow_check)
    record = run_with(tmp_path, FakeClient([OK_DECISION_MAKER]))[0]
    assert record["duration_ms"] < 200


def test_a_stopped_run_resumes_without_calling_the_model_again(tmp_path):
    first = FakeClient([OK_DECISION_MAKER])
    run_with(tmp_path, first, repeats=1)
    second = FakeClient([OK_DECISION_MAKER])
    records = run_with(tmp_path, second, repeats=3)
    assert first.calls == 1 and second.calls == 2
    assert [r["repeat"] for r in records] == [1, 2, 3]


def test_resuming_with_other_settings_stops_before_any_call(tmp_path):
    run_with(tmp_path, FakeClient([OK_DECISION_MAKER]))
    client = FakeClient([OK_DECISION_MAKER])
    for settings in ({"temperature": 0.7}, {"constrained_json": True}):
        with pytest.raises(SystemExit, match="other settings"):
            run(tmp_path, SMALL, ["decision_maker"], [Writer("fake")], 2,
                make_client=lambda writer, audience: client, **settings)
    with pytest.raises(SystemExit, match="other settings"):  # another result type
        run(tmp_path, XAI_MINIMALIST, ["decision_maker"], [Writer("fake")], 1,
            make_client=lambda writer, audience: client)
    assert client.calls == 0
    assert len(read_records(tmp_path)) == 1


def test_a_half_written_last_line_is_dropped_and_the_run_resumes(tmp_path):
    run_with(tmp_path, FakeClient([OK_DECISION_MAKER]), repeats=1)
    with (tmp_path / "replies.jsonl").open("a") as f:
        f.write('{"input": "small", "inpu')  # the process was killed while writing
    with pytest.warns(UserWarning, match="half-written last line"):
        records = run_with(tmp_path, FakeClient([OK_DECISION_MAKER]), repeats=2)
    assert [r["repeat"] for r in records] == [1, 2]


def test_a_last_line_without_a_newline_gets_one_before_the_next_record(tmp_path):
    """Killed after the JSON was written but before its newline: the line is valid, so it is
    kept, and the next record must not be glued onto it."""
    run_with(tmp_path, FakeClient([OK_DECISION_MAKER]), repeats=1)
    path = tmp_path / "replies.jsonl"
    path.write_text(path.read_text().rstrip("\n"))
    records = run_with(tmp_path, FakeClient([OK_DECISION_MAKER]), repeats=2)
    assert [r["repeat"] for r in records] == [1, 2]


def test_calls_that_failed_are_tried_again_on_resume(tmp_path):
    """Ollama was not running: rerunning the same command must call again, not skip."""
    run_with(tmp_path, FakeClient([LLMError("connection refused")]))
    client = FakeClient([OK_DECISION_MAKER])
    records = run_with(tmp_path, client)
    assert client.calls == 1
    assert [r["status"] for r in records] == ["error", "ok"]


def test_the_error_names_the_line_in_the_file_counting_blank_lines(tmp_path):
    (tmp_path / "replies.jsonl").write_text('{"a": 1}\n\n{"b": 2}\nnot json\n{"c": 3}\n')
    with pytest.raises(ValueError, match="line 4"):
        read_records(tmp_path)


def test_a_broken_line_that_is_not_the_last_is_an_error(tmp_path):
    (tmp_path / "replies.jsonl").write_text('not json\n{"a": 1}\n')
    with pytest.raises(ValueError, match="line 1"):
        read_records(tmp_path)


# ── the command line ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("argv, message", [
    (["--writers", "phi4-mini", "--name", "x", "--inputs", "lao_small"], "unknown input"),
    (["--writers", "phi4-mini", "--name", "x", "--audiences", "epidemologist"], "unknown audience"),
    (["--writers", "anthropic:", "--name", "x"], "no model name"),
    (["--writers", " , ,", "--name", "x"], "no writers"),
])
def test_a_mistyped_input_or_audience_gives_a_clear_error(argv, message, capsys):
    with pytest.raises(SystemExit):
        main(argv)
    assert message in capsys.readouterr().err


def test_a_missing_claude_key_stops_before_the_run_starts(monkeypatch):
    import evals.run

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(evals.run, "run", lambda *a, **k: pytest.fail("the run started"))
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        main(["--writers", "phi4-mini,anthropic:claude-sonnet-5-5", "--name", "x"])


# ── Claude only gets approved example data ────────────────────────────────────

def test_a_claude_writer_with_an_unapproved_input_stops_before_any_call(tmp_path):
    unapproved = tmp_path / "copy.nc"
    shutil.copy(DATA / "eval.nc", unapproved)
    with unapproved.open("ab") as f:
        f.write(b"x")  # a different hash
    client = FakeClient([OK_DECISION_MAKER])
    with pytest.raises(SystemExit, match="not on the approved example list"):
        run(tmp_path / "out", {"copy": unapproved}, ["decision_maker"], [Writer("claude-sonnet-5-5", "claude")], 1,
            make_client=lambda writer, audience: client)
    assert client.calls == 0
    assert not (tmp_path / "out" / "replies.jsonl").exists()


def test_a_claude_writer_may_use_the_approved_examples(tmp_path):
    inputs = {"small": DATA / "eval.nc", "large": DATA / "lao_naive_eval.nc"}
    records = run_with(tmp_path, FakeClient([OK_DECISION_MAKER]), inputs=inputs,
                       writers=(Writer("claude-sonnet-5-5", "claude"),))
    assert len(records) == 2


# ── writers ───────────────────────────────────────────────────────────────────

def test_writers_are_read_from_a_comma_separated_list_and_claude_needs_a_prefix():
    assert parse_writers("qwen2.5:3b, phi4-mini,anthropic:claude-sonnet-5-5") == [
        Writer("qwen2.5:3b", "ollama"), Writer("phi4-mini", "ollama"), Writer("claude-sonnet-5-5", "claude"),
    ]


def test_a_local_model_named_claude_stays_local():
    """Only the explicit prefix sends a writer to Anthropic's API, never the name alone."""
    assert parse_writers("claude-local") == [Writer("claude-local", "ollama")]


def test_a_local_writer_runs_at_the_given_temperature_on_localhost():
    config = writer_config(Writer("phi4-mini", "ollama"), temperature=0.0)
    assert config.base_url == "http://localhost:11434/v1"
    assert config.temperature == 0.0


def test_a_claude_writer_needs_an_api_key_and_sends_no_temperature(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        writer_config(Writer("claude-sonnet-5-5", "claude"), temperature=0.0)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    config = writer_config(Writer("claude-sonnet-5-5", "claude"), temperature=0.0)
    assert config.temperature is None  # this Claude model rejects the parameter


# ── result types ──────────────────────────────────────────────────────────────

XAI_MINIMALIST = {"xai_minimalist": INPUTS["xai_minimalist"]}
CAUSAL_DECISION_MAKER = json.dumps({"summary": "Rainfall causes outbreaks in Bokeo.", "sections": []})


def test_an_xai_reply_is_checked_with_the_xai_steps_and_records_its_result_type(tmp_path):
    good, causal = run_with(tmp_path, FakeClient([GOOD[("minimalist", "decision_maker")], CAUSAL_DECISION_MAKER]),
                            inputs=XAI_MINIMALIST, repeats=2)
    assert (good["result_type"], good["status"]) == ("xai", "ok")
    assert causal["status"] == "failed" and "causal" in causal["failed_steps"]


def test_an_evaluation_record_says_so(tmp_path):
    assert run_with(tmp_path, FakeClient([OK_DECISION_MAKER]))[0]["result_type"] == "evaluation"


def test_one_run_takes_one_result_type(tmp_path):
    with pytest.raises(ValueError, match="one result type"):
        run_with(tmp_path, FakeClient([OK_DECISION_MAKER]), inputs={**SMALL, **XAI_MINIMALIST})


def test_the_settings_record_the_writer_prompt_version(tmp_path):
    run_with(tmp_path, FakeClient([OK_DECISION_MAKER]))
    saved = json.loads((tmp_path / "settings.json").read_text())
    assert saved["writer_prompt"] == writer_prompt_version("evaluation")
    assert writer_prompt_version("evaluation") != writer_prompt_version("xai")


def test_resuming_after_a_writer_prompt_changed_stops_before_any_call(tmp_path, monkeypatch):
    run_with(tmp_path, FakeClient([OK_DECISION_MAKER]))
    monkeypatch.setitem(SYSTEM_PROMPTS, ("evaluation", "epidemiologist"), "another prompt")
    client = FakeClient([OK_DECISION_MAKER])
    with pytest.raises(SystemExit, match="other settings"):
        run(tmp_path, SMALL, ["decision_maker"], [Writer("fake")], 2, make_client=lambda writer, audience: client)
    assert client.calls == 0


def test_an_old_run_without_a_writer_prompt_version_stops_before_any_call(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"result_type": "xai", "temperature": 0.0,
                                                        "constrained_json": False}))
    client = FakeClient([OK_DECISION_MAKER])
    with pytest.raises(SystemExit, match="no writer prompt version"):
        run(tmp_path, XAI_MINIMALIST, ["decision_maker"], [Writer("fake")], 1, make_client=lambda writer, audience: client)
    assert client.calls == 0


def test_a_claude_writer_stops_when_one_file_of_an_xai_input_is_not_approved(tmp_path):
    folder = tmp_path / "minimalist"
    shutil.copytree(INPUTS["xai_minimalist"].path, folder)
    (folder / "seed_4.json").write_text((folder / "seed_4.json").read_text() + " ")
    item = Input("xai", folder, dataset=INPUTS["xai_minimalist"].dataset)
    client = FakeClient([OK_DECISION_MAKER])
    with pytest.raises(SystemExit, match="reads seed_4.json, which is not on the approved example list"):
        run(tmp_path / "out", {"copy": item}, ["decision_maker"], [Writer("claude-sonnet-5-5", "claude")], 1,
            make_client=lambda writer, audience: client)
    assert client.calls == 0


def test_the_inputs_must_be_of_the_chosen_result_type(capsys):
    with pytest.raises(SystemExit):
        main(["--writers", "phi4-mini", "--name", "x", "--result-type", "xai", "--inputs", "laos_small"])
    assert "unknown input(s) for xai" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["signal_clear", "signal_just_missed", "signal_not_judged", "signal_c_sum_january"])
def test_a_signal_reply_is_checked_with_the_signal_steps(tmp_path, name):
    inputs = {name: INPUTS[name]}
    good = correct_reply(facts_for(INPUTS[name], "decision_maker"), "decision_maker")
    record, = run_with(tmp_path / "good", FakeClient([good]), inputs=inputs)
    assert (record["result_type"], record["status"], record["problems"]) == ("signal", "ok", [])
    wrong = good.replace(INPUTS[name].cell[0], "Bokeo")
    assert run_with(tmp_path / "wrong", FakeClient([wrong]), inputs=inputs)[0]["status"] == "failed"
