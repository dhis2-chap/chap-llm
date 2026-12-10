"""Tests for the approved example-data list: only listed files may go to an external LLM."""

import hashlib
from pathlib import Path

import pytest

from chap_llm.llm.example_data import approved_hashes, file_sha256, is_approved_example

REPO = Path(__file__).resolve().parents[2]


def write(tmp_path, name, content: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_file_sha256_matches_hashlib(tmp_path):
    path = write(tmp_path, "a.nc", b"some bytes")
    assert file_sha256(path) == hashlib.sha256(b"some bytes").hexdigest()


def test_a_listed_file_is_approved(tmp_path):
    data = write(tmp_path, "a.nc", b"example")
    approved = write(tmp_path, "list.txt", f"{file_sha256(data)}  a.nc (example)\n".encode())
    assert is_approved_example(data, approved)


def test_a_file_that_is_not_listed_is_refused(tmp_path):
    data = write(tmp_path, "real.nc", b"real country data")
    approved = write(tmp_path, "list.txt", f"{hashlib.sha256(b'other').hexdigest()}  other\n".encode())
    assert not is_approved_example(data, approved)


def test_an_edited_file_must_be_approved_again(tmp_path):
    data = write(tmp_path, "a.nc", b"example")
    approved = write(tmp_path, "list.txt", f"{file_sha256(data)}  a.nc\n".encode())
    data.write_bytes(b"example, edited")
    assert not is_approved_example(data, approved)


def test_a_missing_list_approves_nothing(tmp_path):
    data = write(tmp_path, "a.nc", b"example")
    assert not is_approved_example(data, tmp_path / "no_such_list.txt")


def test_comments_and_blank_lines_are_ignored_and_case_does_not_matter(tmp_path):
    approved = write(tmp_path, "list.txt", b"# a comment\n\nABCDEF12  note\n")
    assert approved_hashes(approved) == {"abcdef12"}


@pytest.mark.parametrize("name", ["eval.nc", "lao_naive_eval.nc"])
def test_the_laos_examples_are_on_the_committed_list(name):
    assert is_approved_example(REPO / "tests/data" / name, REPO / "tests/data/example_hashes.txt")
