"""The header every eval report starts with: when, which code, which run, which inputs.

So a report read weeks later, or by another developer, says what it is a report of.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from evals.inputs import REPO


def now() -> datetime:
    return datetime.now().replace(microsecond=0)


def reports_dir(run_dir: Path) -> Path:
    """reports/ in the run folder. A report is a view of the data (replies.jsonl,
    judgements.jsonl): only the latest is kept, and it can be rebuilt at any time."""
    path = Path(run_dir) / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def code_version() -> str:
    """Branch and commit of chap-llm, and whether there were uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()

    try:
        branch, commit = git("branch", "--show-current"), git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git checkout)"
    return f"branch {branch or '(detached)'}, commit {commit}" + (" + uncommitted changes" if dirty else "")


def run_settings(run_dir: Path) -> str:
    path = Path(run_dir) / "settings.json"
    if not path.exists():
        return "unknown (no settings.json)"
    settings = json.loads(path.read_text())
    schema = "on" if settings.get("constrained_json") else "off"
    prompt = f", writer prompt {settings['writer_prompt']}" if settings.get("writer_prompt") else ""
    return (f"{settings.get('result_type') or 'evaluation'}, temperature {settings.get('temperature')} "
            f"(local writers; Claude uses its own), reply schema {schema}{prompt}")


def replies_written(run_dir: Path) -> str:
    path = Path(run_dir) / "replies.jsonl"
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if path.exists() else "unknown"


def inputs_line(records: list[dict[str, Any]]) -> str:
    """Each input with the start of its SHA-256, in first-seen order."""
    seen = dict.fromkeys((r["input"], r["input_sha256"][:8]) for r in records)
    return ", ".join(f"{name} (sha {sha})" for name, sha in seen) or "-"


def writers_line(records: list[dict[str, Any]]) -> str:
    seen = dict.fromkeys((r["writer"], r.get("backend")) for r in records)
    return ", ".join(name + (" (Claude)" if backend == "claude" else "") for name, backend in seen) or "-"


def header(title: str, rows: list[tuple[str, str]]) -> list[str]:
    """The title and a two-column table of what the report is about."""
    return [f"# {title}", "", "| | |", "|---|---|", *[f"| {label} | {cell(value)} |" for label, value in rows], ""]


def cell(text: Any) -> str:
    """Text that is safe inside a Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")
