# chap-llm

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)

LLM-based building blocks that explain [Chap](https://chap.dhis2.org/) model results to different audiences — epidemiologists, district health officers, and decision makers.

## What it does

Chap produces ML model evaluations, explainability results (LIME), and signals (warnings about possible outbreaks). `chap-llm` takes those outputs and generates natural-language explanations tailored to the reader's role and knowledge level.

**Pipeline:**

```
Chap output → Adapter → Contract → Facts layer → Prompt → LLM → Output check
```

The facts layer classifies all numbers in code before anything reaches the LLM. The LLM only phrases — it never interprets raw numbers.

## Audiences

| Value | Reader | Gets |
|---|---|---|
| `epidemiologist` | Technical — knows CRPS, sensitivity, baseline models | Full metric detail, caveats, methodology |
| `district_health_officer` | Operational — acts on signals | Operational summary, counts, signal context |
| `decision_maker` | Strategic — allocates resources | High-level reliability, what the model does and doesn't know |

## Privacy

The LLM runs locally, under the control of whoever deploys Chap (team decision 2026-11-25). In production `chap-llm` does not call external LLM APIs, and it does not anonymize location names. The facts layer sends derived, aggregated metrics only — never raw case counts or patient data.

The LLM client must document this rule in its config and log a warning when its `base_url` is not a local host. In production the LLM runs only on a host the deployer controls. During development two backends are allowed: a local Ollama server, or Claude through Anthropic's OpenAI-compatible endpoint. Claude is only for example or synthetic data (such as the Laos example, or larger data we generate ourselves), never real country data. See "Privacy" in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Development backends

Both backends use the same code and the same protocol (`POST {base_url}/chat/completions`). Switching between them, or to a production host, is a config change only.

Local Ollama (no API key):

```python
from chap_llm.llm.config import LLMConfig

config = LLMConfig(base_url="http://localhost:11434/v1", model="<ollama-model>")
```

Claude, with example or synthetic data only:

```python
from pydantic import SecretStr
from chap_llm.llm.config import LLMConfig

config = LLMConfig(
    base_url="https://api.anthropic.com/v1",
    model="<claude-model>",
    api_key=SecretStr("<your key, read from the environment, never committed>"),
    temperature=None,  # newer Claude models reject the temperature parameter
    max_retries=1,
)
```

Check a backend by hand with the smoke script. It sends one tiny prompt with no data in it and prints the reply, duration and token counts:

```bash
uv run python scripts/smoke_llm.py --backend ollama --model qwen2.5:3b
ANTHROPIC_API_KEY=... uv run python scripts/smoke_llm.py --backend claude --model <claude-model>
```

For Ollama, start the server and pull the model first (`ollama pull qwen2.5:3b`). Never commit a key; `.env` is gitignored.

Creating a client for a host that is not local logs a warning. Against `api.anthropic.com` that warning is expected during development.

## Development

Requires [uv](https://docs.astral.sh/uv/) and a local clone of [chap-core](https://github.com/dhis2-chap/chap-core) at `../chap-core`.

```bash
uv sync --extra dev
uv run pytest tests/ -v
```

## Contributing

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for design decisions and pipeline details.

Use the PR template in `.github/PULL_REQUEST_TEMPLATE.md` when opening a pull request.

Issues: [https://github.com/dhis2-chap/chap-llm/issues](https://github.com/dhis2-chap/chap-llm/issues)
