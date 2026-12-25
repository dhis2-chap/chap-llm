"""explain(): facts -> prompt -> LLM -> output check, as one ExplanationResponse."""

from pathlib import Path

import pytest

from chap_llm.explain import explain
from chap_llm.facts import build_evaluation_facts
from chap_llm.llm.client import ReplyCutOff
from tests.check.xai.sample_facts import xai_facts

DATA = Path(__file__).parent / "check" / "data"


class FakeClient:
    """Returns a fixed reply (or raises) and remembers the prompt it got."""

    def __init__(self, reply: str = "", error: Exception | None = None):
        self.reply, self.error, self.calls = reply, error, []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture
def laos_facts(laos_evaluation):
    return build_evaluation_facts(laos_evaluation, "epidemiologist")


def test_a_reply_that_passes_the_check_is_returned_with_the_code_written_caveats(laos_facts):
    client = FakeClient((DATA / "claude_epidemiologist.json").read_text())
    response = explain(laos_facts, "epidemiologist", client)
    assert response.status == "ok" and response.problems == []
    assert response.explanation["summary"] and response.explanation["sections"]
    assert {caveat["code"] for caveat in response.explanation["caveats"]} == set(laos_facts["caveats"])
    assert response.source_facts == laos_facts
    assert "Facts:" in client.calls[0][1]  # the facts went into the prompt


def test_a_reply_that_fails_the_check_is_not_returned(laos_facts):
    reply = (DATA / "claude_epidemiologist.json").read_text().replace("44.556", "45.556")
    response = explain(laos_facts, "epidemiologist", FakeClient(reply))
    assert response.status == "failed" and response.explanation is None
    assert "numbers" in response.failed_steps and response.problems


def test_no_usable_reply_is_an_llm_error_without_the_partial_reply(laos_facts):
    client = FakeClient(error=ReplyCutOff("cut off", partial_reply='{"summary": "Vientiane'))
    response = explain(laos_facts, "epidemiologist", client)
    assert response.status == "llm_error" and response.explanation is None
    assert response.problems == ["No usable reply from the LLM: ReplyCutOff."]


def test_xai_facts_go_through_the_xai_prompt_and_check():
    facts = xai_facts("minimalist")
    client = FakeClient("not json")
    response = explain(facts, "epidemiologist", client, result_type="xai")
    assert (response.result_type, response.status, response.failed_steps) == ("xai", "failed", ["parse"])
    assert client.calls  # the LLM was called with the xai prompt


@pytest.mark.parametrize("audience,result_type", [("journalist", "evaluation"), ("epidemiologist", "lime")])
def test_a_bad_audience_or_result_type_stops_before_the_llm(laos_facts, audience, result_type):
    client = FakeClient("{}")
    with pytest.raises(ValueError):
        explain(laos_facts, audience, client, result_type=result_type)
    assert client.calls == []


def test_facts_for_another_audience_stop_before_the_llm(laos_facts):
    client = FakeClient("{}")
    with pytest.raises(ValueError):
        explain(laos_facts, "decision_maker", client)
    assert client.calls == []
