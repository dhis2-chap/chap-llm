"""LLM client: sends a finished prompt to an OpenAI-compatible server, returns the reply text.

It builds no prompts, computes nothing and parses nothing. Prompts and replies hold
location names and metrics, so they are never logged or put in error messages.
"""

from __future__ import annotations

import logging
import time
from types import TracebackType
from typing import Protocol

import httpx

from chap_llm.llm.config import LLMConfig

logger = logging.getLogger(__name__)

RETRY_STATUS_CODES = {429, 503, 529}  # rate limited / unavailable / overloaded
MAX_RETRY_WAIT = 60.0  # never wait longer than this, whatever Retry-After says


class LLMError(Exception):
    """The LLM call failed. The message never contains the prompt."""


class ReplyCutOff(LLMError):
    """The reply stopped at max_tokens. The partial text is kept on ``partial_reply``
    (for the eval harness), never in the message: it can hold location names."""

    def __init__(self, message: str, partial_reply: str | None):
        super().__init__(message)
        self.partial_reply = partial_reply


class EmptyReply(LLMError):
    """The server answered, but the model's reply had no text: the model's failure, not the
    server's (the eval harness counts it against the model)."""


class LLMClient(Protocol):
    """What the later layers depend on. Tests can use a small fake with this method."""

    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatibleClient:
    """Calls ``POST {base_url}/chat/completions``. Works with Ollama, vLLM, llama.cpp
    and Anthropic's OpenAI-compatible endpoint: switching backend is a config change."""

    def __init__(self, config: LLMConfig, transport: httpx.BaseTransport | None = None) -> None:
        self._config = config
        if not config.is_trusted_host():
            logger.warning(
                "LLM host %r is not local and not in trusted_hosts: facts will leave the "
                "deployer's control. Allowed in development with example or synthetic data "
                "only. In production the host must be one the deployer controls.",
                config.host,
            )
        headers = {}
        if config.api_key is not None:
            headers["Authorization"] = f"Bearer {config.api_key.get_secret_value()}"
        self._http = httpx.Client(
            base_url=config.base_url,
            headers=headers,
            timeout=httpx.Timeout(config.read_timeout, connect=config.connect_timeout),
            transport=transport,
        )

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self._config.max_tokens,
        }
        if self._config.temperature is not None:
            body["temperature"] = self._config.temperature
        if self._config.response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": self._config.response_schema},
            }
        started = time.perf_counter()
        response = self._post_with_retries(body)
        content = self._read_reply(response)
        self._log_call(response, started)
        return content

    # ── sending ───────────────────────────────────────────────────────────────

    def _post_with_retries(self, body: dict) -> httpx.Response:
        """Send the request. Retry only on 429, 503 and 529, and only max_retries times."""
        attempt = 0
        while True:
            response = self._post_once(body)
            if response.status_code == 200:
                return response
            can_retry = response.status_code in RETRY_STATUS_CODES and attempt < self._config.max_retries
            if not can_retry:
                # The server's error body is left out: some servers echo the rejected input.
                raise LLMError(f"LLM server at {self._config.base_url} returned HTTP {response.status_code}.")
            attempt += 1
            time.sleep(self._retry_wait(response))

    def _retry_wait(self, response: httpx.Response) -> float:
        """Seconds to wait: Retry-After if the server sent a number, else retry_delay."""
        try:
            wait = float(response.headers["retry-after"])
        except (KeyError, ValueError):
            return self._config.retry_delay
        return min(max(wait, 0.0), MAX_RETRY_WAIT)

    def _post_once(self, body: dict) -> httpx.Response:
        c = self._config
        try:
            return self._http.post("/chat/completions", json=body)
        except httpx.ConnectTimeout as exc:
            raise LLMError(f"Timed out connecting to {c.base_url} after {c.connect_timeout}s (connect timeout).") from exc
        except httpx.ReadTimeout as exc:
            raise LLMError(f"No reply from {c.base_url} within {c.read_timeout}s (read timeout).") from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"Request to {c.base_url} timed out ({type(exc).__name__}).") from exc
        except httpx.ConnectError as exc:
            raise LLMError(f"Could not connect to {c.base_url}. Is the LLM server running?") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Request to {c.base_url} failed: {type(exc).__name__}.") from exc

    # ── reading ───────────────────────────────────────────────────────────────

    def _read_reply(self, response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("The LLM server's reply is not JSON.") from exc
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("The LLM server's reply has no choices[0].message.content.") from exc
        if choice.get("finish_reason") == "length":
            raise ReplyCutOff(
                f"The reply was cut off at max_tokens={self._config.max_tokens}. "
                "Raise max_tokens or shorten the prompt.",
                partial_reply=content if isinstance(content, str) and content.strip() else None,
            )
        if not isinstance(content, str) or not content.strip():
            raise EmptyReply("The LLM server returned an empty reply.")
        return content

    def _log_call(self, response: httpx.Response, started: float) -> None:
        usage = response.json().get("usage")
        if not isinstance(usage, dict):
            usage = {}
        logger.info(
            "LLM call: host=%s model=%s duration_ms=%d prompt_tokens=%s completion_tokens=%s",
            self._config.host,
            self._config.model,
            (time.perf_counter() - started) * 1000,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
