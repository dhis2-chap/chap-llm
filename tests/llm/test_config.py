"""Tests for LLMConfig: the secret key and the trusted-host rule."""

import pytest
from pydantic import SecretStr, ValidationError

from chap_llm.llm.config import LLMConfig


def make_config(base_url="http://localhost:11434/v1", **kw) -> LLMConfig:
    return LLMConfig(base_url=base_url, model="test-model", **kw)


def test_api_key_does_not_appear_in_repr():
    config = make_config(api_key=SecretStr("sk-secret-123"))
    assert "sk-secret-123" not in repr(config)
    assert "sk-secret-123" not in str(config)


def test_defaults_match_the_spec():
    config = make_config()
    assert config.api_key is None
    assert config.max_retries == 0
    assert config.temperature == 0.0
    assert config.connect_timeout == 5.0
    assert config.read_timeout == 120.0
    assert config.trusted_hosts == []


def test_base_url_without_a_host_is_rejected():
    with pytest.raises(ValidationError):
        make_config(base_url="localhost:11434")


def test_trailing_slash_is_removed_from_base_url():
    assert make_config(base_url="http://localhost:11434/v1/").base_url == "http://localhost:11434/v1"


@pytest.mark.parametrize("base_url", [
    "http://localhost:11434/v1",
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.2:11434/v1",   # the whole 127.0.0.0/8 range is loopback
    "http://[::1]:11434/v1",
])
def test_loopback_hosts_are_trusted(base_url):
    assert make_config(base_url=base_url).is_trusted_host()


@pytest.mark.parametrize("base_url", [
    "https://api.anthropic.com/v1",
    "http://192.168.1.20:11434/v1",         # private network is NOT trusted without trusted_hosts
    "http://ollama:11434/v1",               # a Docker name is not trusted until it is listed
    "http://localhost.evil.com/v1",         # looks local, is not
])
def test_other_hosts_are_not_trusted(base_url):
    assert not make_config(base_url=base_url).is_trusted_host()


def test_host_listed_in_trusted_hosts_is_trusted():
    config = make_config(base_url="http://ollama:11434/v1", trusted_hosts=["ollama"])
    assert config.is_trusted_host()


def test_api_key_is_refused_over_plain_http_to_an_untrusted_host():
    with pytest.raises(ValidationError, match="only sent over https"):
        make_config(base_url="http://api.example.com/v1", api_key=SecretStr("sk-test"))


@pytest.mark.parametrize("base_url, trusted", [
    ("https://api.example.com/v1", []),
    ("http://localhost:11434/v1", []),
    ("http://ollama:11434/v1", ["ollama"]),
])
def test_api_key_is_allowed_over_https_or_to_a_trusted_host(base_url, trusted):
    assert make_config(base_url=base_url, trusted_hosts=trusted, api_key=SecretStr("sk-test")).api_key is not None
