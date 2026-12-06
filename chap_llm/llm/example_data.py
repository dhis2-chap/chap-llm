"""Which data files may be sent to an external LLM such as Claude.

Privacy rule: Claude is only for example or synthetic data, never real country data.
Code cannot tell the two apart, so a person approves a file by adding its SHA-256 hash
to ``tests/data/example_hashes.txt`` in a pull request, where a reviewer sees it.
Any change to a file changes its hash, so an edited or regenerated file must be
approved again.

File format: one entry per line, ``<sha256>  <note>``. Empty lines and lines that
start with ``#`` are ignored.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    """The SHA-256 hash of a file, as lower-case hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def approved_hashes(list_path: str | Path) -> set[str]:
    """The hashes in the approved list. A missing list approves nothing."""
    path = Path(list_path)
    if not path.is_file():
        return set()
    hashes: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            hashes.add(line.split()[0].lower())
    return hashes


def is_approved_example(data_path: str | Path, list_path: str | Path) -> bool:
    """True only if the file's hash is in the approved list."""
    return file_sha256(data_path) in approved_hashes(list_path)
