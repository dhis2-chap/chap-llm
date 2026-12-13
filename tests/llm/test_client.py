"""Tests for the LLM client. No network, no real model, no API key (httpx.MockTransport)."""

import json
import logging

import httpx
import pytest
from pydantic import SecretStr

from chap_llm.llm.client import EmptyReply, LLMError, OpenAICompatibleClient, ReplyCutOff
from chap_llm.llm.config import LLMConfig

SYSTEM = "SYSTEM-PROMPT-TEXT"
USER = "Facts: Vientiane has a MAE of 12.3"


def reply(content="hello", finish_reason="stop", usage=None):
    """A normal chat-completions reply body."""
    body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
    if usage:
        body["usage"] = usage
    return body


def make_client(handler, base_url="http://localhost:11434/v1", **config_kw):
    config = LLMConfig(base_url=base_url, model="test-model", retry_delay=0, **config_kw)
    return OpenAICompatibleClient(config, transport=httpx.MockTransport(handler))


def always(status=200, json_body=None, text=None):
    """A handler that returns the same response every time."""
    def handler(request):
        if text is not None:
            return httpx.Response(status, text=text)
        return httpx.Response(status, json=json_body if json_body is not None else reply())
    return handler


def raising(exc):
    def handler(request):
        raise exc
    return handler


# ── request and reply ─────────────────────────────────────────────────────────

def test_request_shape_with_api_key_like_claude():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=reply())

    client = make_client(
        handler, base_url="https://api.anthropic.com/v1",
        api_key=SecretStr("sk-test"), max_tokens=500, temperature=0.2,
    )
    client.complete(SYSTEM, USER)

    assert seen["url"] == "https://api.anthropic.com/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"] == {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
        "temperature": 0.2,
        "max_tokens": 500,
    }


def test_temperature_is_left_out_when_it_is_none():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=reply())

    make_client(handler, temperature=None).complete(SYSTEM, USER)
    assert "temperature" not in seen["body"]


def test_no_authorization_header_without_api_key_like_ollama():
    seen = {}

    def handler(request):
        seen["headers"] = dict(request.headers)
        return httpx.Response(200, json=reply())

    make_client(handler).complete(SYSTEM, USER)
    assert "authorization" not in seen["headers"]


def test_successful_reply_returns_the_content():
    assert make_client(always(json_body=reply("the explanation"))).complete(SYSTEM, USER) == "the explanation"


def test_client_works_as_a_context_manager():
    with make_client(always()) as client:
        assert client.complete(SYSTEM, USER) == "hello"


# ── errors ────────────────────────────────────────────────────────────────────

def test_connection_failure_names_the_base_url():
    client = make_client(raising(httpx.ConnectError("refused")))
    with pytest.raises(LLMError, match="localhost:11434/v1") as info:
        client.complete(SYSTEM, USER)
    assert isinstance(info.value.__cause__, httpx.ConnectError)


def test_connect_timeout_names_the_timeout_and_value():
    client = make_client(raising(httpx.ConnectTimeout("slow")), connect_timeout=3.0)
    with pytest.raises(LLMError, match=r"after 3\.0s \(connect timeout\)"):
        client.complete(SYSTEM, USER)


def test_read_timeout_names_the_timeout_and_value():
    client = make_client(raising(httpx.ReadTimeout("slow")), read_timeout=60.0)
    with pytest.raises(LLMError, match=r"within 60\.0s \(read timeout\)"):
        client.complete(SYSTEM, USER)


def test_non_200_gives_the_status_but_not_the_server_body():
    client = make_client(always(status=400, text="the server echoes Vientiane"))
    with pytest.raises(LLMError) as info:
        client.complete(SYSTEM, USER)
    message = str(info.value)
    assert "HTTP 400" in message
    assert "Vientiane" not in message


def test_a_usage_field_that_is_not_an_object_does_not_break_a_good_reply():
    assert make_client(always(json_body=reply("ok", usage="n/a"))).complete(SYSTEM, USER) == "ok"


@pytest.mark.parametrize("handler", [
    always(text="not json at all"),
    always(json_body={"choices": []}),
    always(json_body={"unexpected": True}),
])
def test_reply_that_is_not_a_chat_completion_raises(handler):
    with pytest.raises(LLMError):
        make_client(handler).complete(SYSTEM, USER)


@pytest.mark.parametrize("content", ["", "   \n"])
def test_empty_content_raises(content):
    with pytest.raises(LLMError, match="empty"):
        make_client(always(json_body=reply(content))).complete(SYSTEM, USER)


def test_a_cut_off_reply_keeps_its_text_on_the_error_but_not_in_the_message():
    """The eval harness saves cut-off replies to see why they were cut off."""
    client = make_client(always(json_body=reply('{"summary": "half a sent', finish_reason="length")))
    with pytest.raises(ReplyCutOff) as caught:
        client.complete(SYSTEM, USER)
    assert caught.value.partial_reply == '{"summary": "half a sent'
    assert "half a sent" not in str(caught.value)
    assert isinstance(caught.value, LLMError)  # callers that catch LLMError still catch it


@pytest.mark.parametrize("content", ["", "   ", None])
def test_an_empty_reply_is_its_own_error(content):
    """The model answered with nothing: the model's fault, not the server's (the eval harness counts it)."""
    client = make_client(always(json_body=reply(content)))
    with pytest.raises(EmptyReply):
        client.complete(SYSTEM, USER)


@pytest.mark.parametrize("content", [None, "", "\n\n  "])
def test_a_cut_off_reply_with_no_text_keeps_none(content):
    client = make_client(always(json_body=reply(content, finish_reason="length")))
    with pytest.raises(ReplyCutOff) as caught:
        client.complete(SYSTEM, USER)
    assert caught.value.partial_reply is None


def test_reply_cut_off_at_max_tokens_raises_instead_of_returning_half_a_text():
    client = make_client(always(json_body=reply("half a sent", finish_reason="length")))
    with pytest.raises(LLMError, match="cut off"):
        client.complete(SYSTEM, USER)


def test_error_messages_never_contain_the_prompt():
    client = make_client(always(status=500, text="server error"))
    with pytest.raises(LLMError) as info:
        client.complete(SYSTEM, USER)
    assert SYSTEM not in str(info.value) and "Vientiane" not in str(info.value)


# ── retries ───────────────────────────────────────────────────────────────────

class Sequence:
    """A handler that returns the given statuses in order and counts the calls."""

    def __init__(self, *statuses):
        self.statuses = list(statuses)
        self.calls = 0

    def __call__(self, request):
        status = self.statuses[self.calls]
        self.calls += 1
        return httpx.Response(status, json=reply() if status == 200 else {"error": "x"})


def test_one_retry_recovers_from_a_429():
    handler = Sequence(429, 200)
    assert make_client(handler, max_retries=1).complete(SYSTEM, USER) == "hello"
    assert handler.calls == 2


def test_no_retries_by_default():
    handler = Sequence(429, 200)
    with pytest.raises(LLMError, match="HTTP 429"):
        make_client(handler).complete(SYSTEM, USER)
    assert handler.calls == 1


@pytest.mark.parametrize("header, expected", [("7", 7.0), ("9999", 60.0), ("soon", 2.0)])
def test_retry_waits_for_retry_after_capped_at_60_seconds(monkeypatch, header, expected):
    waits = []
    monkeypatch.setattr("chap_llm.llm.client.time.sleep", waits.append)
    answers = iter([httpx.Response(429, headers={"retry-after": header}, json={}), httpx.Response(200, json=reply())])
    config = LLMConfig(base_url="http://localhost:11434/v1", model="m", max_retries=1, retry_delay=2.0)
    client = OpenAICompatibleClient(config, transport=httpx.MockTransport(lambda request: next(answers)))
    client.complete(SYSTEM, USER)
    assert waits == [expected]


def test_when_retries_run_out_the_last_status_is_reported():
    handler = Sequence(529, 503)
    with pytest.raises(LLMError, match="HTTP 503"):
        make_client(handler, max_retries=1).complete(SYSTEM, USER)
    assert handler.calls == 2


def test_other_errors_are_never_retried():
    handler = Sequence(500, 200)
    with pytest.raises(LLMError, match="HTTP 500"):
        make_client(handler, max_retries=3).complete(SYSTEM, USER)
    assert handler.calls == 1


# ── privacy: host warning and logging ─────────────────────────────────────────

def test_warning_for_an_untrusted_host(caplog):
    with caplog.at_level(logging.WARNING):
        make_client(always(), base_url="https://api.anthropic.com/v1")
    assert "api.anthropic.com" in caplog.text
    assert "leave the deployer's control" in caplog.text


@pytest.mark.parametrize("base_url, trusted", [
    ("http://localhost:11434/v1", []),
    ("http://ollama:11434/v1", ["ollama"]),
])
def test_no_warning_for_localhost_or_a_trusted_host(caplog, base_url, trusted):
    with caplog.at_level(logging.WARNING):
        make_client(always(), base_url=base_url, trusted_hosts=trusted)
    assert caplog.text == ""


def test_info_log_has_host_model_and_tokens_but_never_prompt_or_reply(caplog):
    usage = {"prompt_tokens": 36, "completion_tokens": 2}
    client = make_client(always(json_body=reply("SECRET-REPLY", usage=usage)))
    with caplog.at_level(logging.INFO):
        client.complete(SYSTEM, USER)
    assert "localhost" in caplog.text and "test-model" in caplog.text
    assert "prompt_tokens=36" in caplog.text and "completion_tokens=2" in caplog.text
    assert SYSTEM not in caplog.text and "Vientiane" not in caplog.text and "SECRET-REPLY" not in caplog.text


# ── constrained JSON output ───────────────────────────────────────────────────

SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}


def test_response_format_is_sent_as_a_strict_json_schema_when_configured():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=reply())

    make_client(handler, response_schema=SCHEMA).complete(SYSTEM, USER)
    assert seen["body"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "reply", "strict": True, "schema": SCHEMA},
    }


def test_response_format_is_left_out_by_default():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=reply())

    make_client(handler).complete(SYSTEM, USER)
    assert "response_format" not in seen["body"]
