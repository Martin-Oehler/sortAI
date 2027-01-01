"""Tests for sortai.archive_search, through the Vault that uses it."""
from __future__ import annotations

import os
from pathlib import Path

import fitz
import pytest

from sortai import archive_search
from sortai.vault_tools import Vault, VaultError


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    files = {
        "Alba/A/2021_police.txt": "Alba insurance, household policy HR-2210 for Jane Doe",
        "Alba/B/2020_police.txt": "Alba insurance, legal policy RS-8800 for Jane Doe",
        "Auto/Golf/2023_police.txt": "Alba insurance, car policy F-AB 123 for Jane Doe",
        "Strom/2023_Jahresrechnung.txt": "Stadtwerke, Jane Doe",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def first_line(result: str) -> str:
    return next(line for line in result.splitlines() if line.startswith("- "))


@pytest.mark.parametrize("query, folder", [
    ("RS-8800", "Alba/B"), ("rs-8800", "Alba/B"), ("insurance policy HR-2210 Jane Doe", "Alba/A"),
    ("jahresrechnung", "Strom"), ("golf", "Auto/Golf"),
])
def test_rarest_word_decides(root: Path, query: str, folder: str):
    assert first_line(Vault(root).search(query)).startswith(f"- {folder}/ →")


def test_match_shows_the_text_around_it(root: Path):
    assert "legal policy RS-8800" in Vault(root).search("RS-8800")


@pytest.mark.parametrize("query", ["XY-0000", "", "  "])
def test_no_match_is_an_error_for_the_model(root: Path, query: str):
    with pytest.raises(VaultError):
        Vault(root).search(query)


def test_finds_text_in_pdfs_but_survives_broken_ones(root: Path):
    doc = fitz.open()
    doc.new_page().insert_text((50, 50), "Loan D-22-310")
    doc.save(root / "Strom" / "loan.pdf")
    (root / "Strom" / "broken.pdf").write_bytes(b"no pdf")
    assert "loan.pdf" in Vault(root).search("D-22-310")
    assert "broken.pdf" in Vault(root).search("broken")


def test_hidden_internal_and_outside_files_are_not_searched(root: Path):
    (root / "classification-memory.md").write_text("zebra", encoding="utf-8")
    (root / "answer.txt").write_text("zebra", encoding="utf-8")
    (root.parent / "outside").mkdir()
    (root.parent / "outside" / "x.txt").write_text("zebra", encoding="utf-8")
    try:
        (root / "link").symlink_to(root.parent / "outside", target_is_directory=True)
    except OSError:
        pass
    vault = Vault(root, hidden=(root / "answer.txt",))
    with pytest.raises(VaultError):
        vault.search("zebra")
    assert vault.similar("zebra") is None


def test_similar_ranks_by_unusual_words(root: Path):
    result = Vault(root).similar("Alba insurance\nInvoice 2024 for policy RS-8800\nJane Doe")
    assert first_line(result).startswith("- Alba/B/ → 2020_police.txt has in common: rs-8800")


def test_similar_in_an_empty_archive(tmp_path: Path):
    assert Vault(tmp_path).similar("anything") is None


def test_text_is_read_again_only_after_a_change(root: Path, monkeypatch):
    Vault(root).search("Alba")
    reads = []
    extract = archive_search._extract
    monkeypatch.setattr(archive_search, "_extract", lambda p: reads.append(p.name) or extract(p))
    path = root / "Strom" / "2023_Jahresrechnung.txt"
    path.write_text("now about water", encoding="utf-8")
    os.utime(path, (1, 1))
    assert "Strom/" in Vault(root).search("water")
    assert reads == ["2023_Jahresrechnung.txt"]
