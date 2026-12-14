"""The writer models: the LLMs whose replies the harness measures."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Literal

from pydantic import SecretStr

from chap_llm.llm.config import LLMConfig

OLLAMA_URL = "http://localhost:11434/v1"
CLAUDE_URL = "https://api.anthropic.com/v1"
CLAUDE_PREFIX = "anthropic:"  # explicit, so a local model's name never sends data off the machine


@dataclass(frozen=True)
class Writer:
    name: str  # the model name the server knows, e.g. "phi4-mini" or "claude-sonnet-5-5"
    backend: Literal["ollama", "claude"] = "ollama"


def parse_writers(text: str) -> list[Writer]:
    """"qwen2.5:3b,anthropic:claude-sonnet-5-5" -> writers. Only the "anthropic:" prefix
    sends a writer to Claude; every other name goes to the local Ollama server."""
    writers = []
    for name in (part.strip() for part in text.split(",")):
        if name.startswith(CLAUDE_PREFIX):
            writers.append(Writer(name.removeprefix(CLAUDE_PREFIX), "claude"))
        elif name:
            writers.append(Writer(name, "ollama"))
    return writers


def writer_config(writer: Writer, temperature: float, response_schema: dict | None = None,
                  max_tokens: int = 1500) -> LLMConfig:
    """The same settings as scripts/explain_evaluation.py: room for the JSON, and a long
    read timeout because a small local model is slow."""
    if writer.backend == "claude":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            sys.exit("ANTHROPIC_API_KEY is not set. Claude is for approved example data only.")
        return LLMConfig(
            base_url=CLAUDE_URL, model=writer.name, api_key=SecretStr(key), max_tokens=max_tokens,
            max_retries=1, temperature=None,  # this Claude model rejects temperature
            response_schema=response_schema,
        )
    return LLMConfig(
        base_url=OLLAMA_URL, model=writer.name, read_timeout=300, max_tokens=max_tokens,
        temperature=temperature, response_schema=response_schema,
    )
