"""Run the whole pipeline once on an evaluation file: adapter -> facts -> prompt -> LLM -> JSON check.

    uv run python scripts/explain_evaluation.py --model qwen2.5:3b --audience epidemiologist

Defaults to the committed Laos example and a local Ollama server (use --backend claude
for Claude: it only runs on files listed in tests/data/example_hashes.txt). Development only: the output check so far tests
that the reply is valid JSON in the agreed shape, that every number is in the facts,
that outbreak counts (tp, fp, fn, tn) carry the right label, that every status word is
in the facts, and that the threshold strategy and
baseline years are stated, and that the section headings are the ones for the audience.
It does not yet check overclaiming or audience jargon, so read the reply yourself.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from pydantic import SecretStr

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.check import check_reply
from chap_llm.check.schema import explanation_json_schema
from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts import build_evaluation_facts
from chap_llm.llm.client import LLMError, OpenAICompatibleClient
from chap_llm.llm.config import LLMConfig
from chap_llm.llm.example_data import is_approved_example
from chap_llm.prompt import build_prompt


REPO_ROOT = Path(__file__).resolve().parent.parent
APPROVED_LIST = REPO_ROOT / "tests" / "data" / "example_hashes.txt"


def require_approved_example(nc_path: str) -> None:
    """Stop unless the file is on the approved example list: Claude never gets real data.

    The guard covers this script only: the client and LLMConfig do not check the data.
    The file is hashed here and read again by load_evaluation, so do not change it in between.
    """
    if not Path(nc_path).is_file():
        sys.exit(f"STOPPED: {nc_path} does not exist.")
    if not is_approved_example(nc_path, APPROVED_LIST):
        sys.exit(
            f"STOPPED: nothing was sent. {nc_path} is not on the approved example list.\n"
            "Claude is an external service and may only get example or synthetic data, never real\n"
            "country data (privacy rule, CLAUDE.md). If this file is example or synthetic data:\n"
            f"  1. run: shasum -a 256 {nc_path}\n"
            "  2. add the hash and a note to tests/data/example_hashes.txt\n"
            "  3. explain in the pull request why it is not real data, so a reviewer checks it.\n"
            "If it is real data, use --backend ollama (local) instead."
        )
    print(f"{nc_path} is on the approved example list. Its facts will be sent to Claude.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--audience", choices=AUDIENCES, default="epidemiologist")
    parser.add_argument("--nc", default=str(REPO_ROOT / "tests" / "data" / "eval.nc"))
    parser.add_argument("--backend", choices=["ollama", "claude"], default="ollama")
    parser.add_argument("--constrained-json", action="store_true", help="ask the server to return only JSON that fits the reply schema")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.backend == "claude":
        require_approved_example(args.nc)

    facts = build_evaluation_facts(load_evaluation(args.nc), args.audience)
    system, user = build_prompt(facts, args.audience)

    # A longer read timeout and room for the JSON: a small local model is slow.
    if args.backend == "claude":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            sys.exit("ANTHROPIC_API_KEY is not set. Claude is for example data only (the Laos file).")
        config = LLMConfig(
            base_url="https://api.anthropic.com/v1", model=args.model, api_key=SecretStr(key),
            max_tokens=1500, max_retries=1, temperature=None,  # this Claude model rejects temperature
        )
    else:
        config = LLMConfig(
            base_url="http://localhost:11434/v1", model=args.model, read_timeout=300, max_tokens=1500
        )
    if args.constrained_json:
        config = config.model_copy(update={"response_schema": explanation_json_schema(args.audience)})
    try:
        with OpenAICompatibleClient(config) as client:
            reply = client.complete(system, user)
    except LLMError as exc:
        sys.exit(f"LLM call failed: {exc}")

    print("--- RAW REPLY ---")
    print(reply)
    print("--- OUTPUT CHECK ---")
    result = check_reply(reply, args.audience, facts)
    if result.status == "failed":
        sys.exit("FAILED:\n" + "\n".join(f"- {p}" for p in result.problems))
    print(f"ok. sections: {[s.heading for s in result.explanation.sections]}")
    print("caveats (written by code, not by the model):")
    for caveat in result.caveats:
        print(f"- {caveat.text}")


if __name__ == "__main__":
    main()
