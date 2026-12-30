"""scripts/demo_server.py: the request handling, with a fake LLM client (no server, no model)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "demo_server.py"
spec = importlib.util.spec_from_file_location("demo_server", SCRIPT)
demo_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo_server)

URLS = {"qwen2.5:3b": "http://localhost:11434/v1", "qwen2.5:14b": None}


class FakeClient:
    def __init__(self, reply="not json"):
        self.reply = reply

    def complete(self, system, user):
        return self.reply


def request(**payload):
    return demo_server.handle_explain(payload, URLS, lambda writer, url: FakeClient())


def test_an_example_input_is_explained_and_checked():
    status, body = request(input="laos_small", audience="decision_maker", writer="qwen2.5:3b")
    assert status == 200
    assert (body["writer"], body["result_type"], body["status"]) == ("qwen2.5:3b", "evaluation", "failed")
    assert body["failed_steps"] == ["parse"] and "seconds" in body


def test_an_xai_input_goes_through_the_xai_pipeline():
    status, body = request(input="xai_minimalist", audience="epidemiologist", writer="qwen2.5:3b")
    assert (status, body["result_type"]) == (200, "xai")


@pytest.mark.parametrize("payload", [
    {"input": "real_country_data.nc", "audience": "epidemiologist", "writer": "qwen2.5:3b"},
    {"input": "laos_small", "audience": "journalist", "writer": "qwen2.5:3b"},
    {"input": "laos_small", "audience": "epidemiologist", "writer": "gpt-9"},
])
def test_only_known_inputs_audiences_and_writers_are_accepted(payload):
    status, body = request(**payload)
    assert status == 400 and "error" in body


def test_a_writer_without_a_server_says_how_to_configure_it():
    status, body = request(input="laos_small", audience="epidemiologist", writer="qwen2.5:14b")
    assert status == 503 and demo_server.POD_URL_VARIABLE in body["error"]


def test_a_body_that_is_not_an_object_is_refused():
    assert demo_server.handle_explain(["laos_small"], URLS, lambda w, u: FakeClient())[0] == 400


def test_the_14b_writer_is_configured_from_the_environment():
    urls = demo_server.writer_urls({demo_server.POD_URL_VARIABLE: "https://pod.example/v1"})
    assert urls == {"qwen2.5:3b": demo_server.LOCAL_OLLAMA, "qwen2.5:14b": "https://pod.example/v1"}
    assert demo_server.writer_urls({})["qwen2.5:14b"] is None


@pytest.mark.parametrize("origin,allowed", [
    ("http://localhost:5181", True), ("http://127.0.0.1:3000", True),
    ("https://evil.example", False), (None, False), ("http://localhost.evil.example", False),
])
def test_only_pages_on_this_machine_may_call_the_server(origin, allowed):
    assert (demo_server.allowed_origin(origin) is not None) == allowed
