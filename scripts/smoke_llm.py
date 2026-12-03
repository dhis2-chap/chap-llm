"""Manual smoke test of the LLM client against a development backend. Not part of pytest.

    uv run python scripts/smoke_llm.py --backend ollama --model qwen2.5:3b
    ANTHROPIC_API_KEY=... uv run python scripts/smoke_llm.py --backend claude --model <claude-model>

Sends one tiny prompt with no data in it. Never commit a key: .env is gitignored.
"""

import argparse
import logging
import os
import sys
import time

from pydantic import SecretStr

from chap_llm.llm.client import LLMError, OpenAICompatibleClient
from chap_llm.llm.config import LLMConfig

SYSTEM = "You are a test. Answer in one short sentence."
USER = "Say that the connection works."


def build_config(backend: str, model: str) -> LLMConfig:
    if backend == "ollama":
        return LLMConfig(base_url="http://localhost:11434/v1", model=model, max_retries=0)
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set. Export it in your shell first (do not commit it).")
    return LLMConfig(
        base_url="https://api.anthropic.com/v1", model=model, api_key=SecretStr(key),
        max_retries=1, temperature=None,  # newer Claude models reject temperature
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["ollama", "claude"], required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    # The client logs host, model, duration and token counts at INFO (never prompts or replies).
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = build_config(args.backend, args.model)

    started = time.perf_counter()
    try:
        with OpenAICompatibleClient(config) as client:
            text = client.complete(SYSTEM, USER)
    except LLMError as exc:
        hint = ""
        if args.backend == "ollama":
            hint = f"\nStart Ollama and run: ollama pull {args.model}"
        sys.exit(f"LLM call failed: {exc}{hint}")

    print(f"Reply: {text}")
    print(f"Duration: {(time.perf_counter() - started) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
