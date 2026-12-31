"""Tests for sortai.vault_tools."""
from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from sortai.vault_tools import Vault, VaultError


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    (root / "bank" / "statements").mkdir(parents=True)
    (root / "Verträge").mkdir()
    (root / "bank" / "folder-description.md").write_text("Bank mail.", encoding="utf-8")
    (root / "bank" / "note.txt").write_text("a note", encoding="utf-8")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text("secret", encoding="utf-8")
    return root


class TestResolveFolder:
    @pytest.mark.parametrize("raw", [
        "bank/statements", "/bank/statements/", "bank\\statements", "./bank/statements",
        "Bank/STATEMENTS", "archive/bank/statements",
    ])
    def test_accepts_the_ways_models_write_a_path(self, root: Path, raw: str):
        assert Vault(root).resolve_folder(raw) == root / "bank" / "statements"

    @pytest.mark.parametrize("raw", ["", ".", "/"])
    def test_root(self, root: Path, raw: str):
        assert Vault(root).resolve_folder(raw) == root

    def test_decomposed_umlauts_match(self, root: Path):
        assert Vault(root).resolve_folder("Vertra\u0308ge") == root / "Verträge"

    @pytest.mark.parametrize("raw", ["..", "../outside", "bank/../../outside", "C:/Windows", "/etc"])
    def test_cannot_leave_the_archive(self, root: Path, raw: str):
        with pytest.raises(VaultError):
            Vault(root).resolve_folder(raw)

    def test_absolute_path_is_not_followed(self, root: Path):
        with pytest.raises(VaultError):
            Vault(root).resolve_folder(str(root.parent / "outside"))

    def test_error_suggests_similar_folders(self, root: Path):
        with pytest.raises(VaultError, match="statements"):
            Vault(root).resolve_folder("bank/statement")

    def test_links_out_of_the_archive_are_invisible(self, root: Path):
        try:
            (root / "link").symlink_to(root.parent / "outside", target_is_directory=True)
            (root / "link.txt").symlink_to(root.parent / "outside" / "secret.txt")
        except OSError:
            pytest.skip("no permission to create links")
        vault = Vault(root)
        assert "link" not in vault.list_folder(".")
        for call in (lambda: vault.list_folder("link"), lambda: vault.read_file("link.txt")):
            with pytest.raises(VaultError):
                call()


class TestListFolder:
    def test_shows_folders_with_preview_and_description(self, root: Path):
        assert "- bank/ (contains: statements) — Bank mail." in Vault(root).list_folder(".")

    def test_shows_files_but_not_internal_or_hidden_ones(self, root: Path):
        (root / "bank" / "answer.pdf").write_bytes(b"%PDF")
        listing = Vault(root, hidden=(root / "bank" / "answer.pdf",)).list_folder("bank")
        assert "- note.txt" in listing
        assert "answer.pdf" not in listing
        assert "folder-description.md" not in listing

    def test_never_shows_the_path_of_the_archive(self, root: Path):
        assert str(root.parent) not in Vault(root).list_folder("bank")

    def test_long_file_lists_are_cut_and_say_so(self, root: Path):
        for i in range(25):
            (root / "bank" / "statements" / f"{i:02}.pdf").write_bytes(b"%PDF")
        listing = Vault(root).list_folder("bank/statements")
        assert "19.pdf" in listing and "20.pdf" not in listing
        assert "5 more files not shown" in listing

    def test_large_folders_lose_details_before_names(self, root: Path):
        for i in range(100):
            (root / f"f{i:03}").mkdir()
            (root / f"f{i:03}" / "folder-description.md").write_text("x" * 200, encoding="utf-8")
        listing = Vault(root).list_folder(".")
        assert "xxx" not in listing
        assert "- f099/" in listing


class TestOverview:
    def test_small_archive_is_shown_completely(self, root: Path):
        assert Vault(root).overview() == (
            "All folders of the archive:\n- Verträge/\n- bank/ — Bank mail.\n  - statements/"
        )

    def test_large_archive_is_cut_at_a_whole_level(self, root: Path):
        for i in range(300):
            (root / "bank" / "statements" / f"customer_{i:03}").mkdir()
        overview = Vault(root).overview()
        assert overview.startswith("The top 2 folder levels")
        assert "statements/" in overview and "customer_" not in overview

    def test_empty_archive(self, tmp_path: Path):
        assert "(none)" in Vault(tmp_path).overview()

    def test_very_wide_archive_falls_back_to_the_listing(self, root: Path):
        for i in range(400):
            (root / f"folder_{i:03}").mkdir()
        assert "more folders not shown" in Vault(root).overview()


class TestReadFile:
    def test_folder_shows_the_beginning_of_its_last_files(self, root: Path):
        for i in range(5):
            (root / "Verträge" / f"{i}.txt").write_text(f"text {i} " + "x" * 2000, encoding="utf-8")
        text = Vault(root).read_file("Verträge/")
        assert text.startswith("3 of 5 files in Verträge:")
        assert "text 4" in text and "text 2" in text and "text 1" not in text
        assert len(text) < 1800

    def test_unreadable_file_does_not_hide_the_others(self, root: Path):
        (root / "bank" / "broken.pdf").write_bytes(b"no pdf")
        text = Vault(root).read_file("bank")
        assert "a note" in text and "cannot be read" in text
        assert "Bank mail." not in text  # the folder description is not a document

    def test_folder_without_own_files_shows_one_from_each_subfolder(self, root: Path):
        for name in ("a", "b"):
            (root / "Verträge" / name).mkdir()
            (root / "Verträge" / name / "1.txt").write_text(f"past {name}", encoding="utf-8")
            (root / "Verträge" / name / "2.txt").write_text(f"new {name}", encoding="utf-8")
        text = Vault(root).read_file("Verträge")
        assert "new a" in text and "new b" in text and "past" not in text

    def test_folder_without_files(self, root: Path):
        with pytest.raises(VaultError, match="no files to read"):
            Vault(root).read_file("bank/statements")

    def test_text_file(self, root: Path):
        assert Vault(root).read_file("bank/note.txt") == "Beginning of bank/note.txt:\na note"

    def test_pdf_excerpt_is_cut(self, root: Path):
        doc = fitz.open()
        for _ in range(3):
            page = doc.new_page()
            for i in range(50):
                page.insert_text((50, 50 + i * 14), "Account statement of the bank")
        doc.save(root / "bank" / "long.pdf")
        text = Vault(root).read_file("bank/long.pdf")
        assert "Account statement" in text
        assert text.endswith("[truncated]")
        assert len(text) < 1600

    @pytest.mark.parametrize("name, content", [
        ("broken.pdf", b"not a pdf"), ("empty.txt", b""), ("image.png", b"\x89PNG"),
    ])
    def test_unreadable_files_give_an_error_for_the_model(self, root: Path, name: str, content: bytes):
        (root / name).write_bytes(content)
        with pytest.raises(VaultError):
            Vault(root).read_file(name)

    @pytest.mark.parametrize("raw", ["bank/missing.pdf", "../outside/secret.txt"])
    def test_other_paths_are_refused(self, root: Path, raw: str):
        with pytest.raises(VaultError):
            Vault(root).read_file(raw)
