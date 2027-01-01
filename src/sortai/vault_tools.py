"""Read-only view of the archive for the filing agent.

Every path the model sends or sees is relative to the archive root and written
with forward slashes. Paths are resolved by walking real directory entries, so
``..``, absolute paths and links that lead out of the archive cannot escape it.
"""

from __future__ import annotations

import difflib
import unicodedata
from pathlib import Path

import pdfplumber

from sortai.archive_search import ArchiveSearch
from sortai.folder_navigator import FolderInfo, list_children_with_info

_MAX_LISTING_CHARS = 4000
_MAX_FILES_SHOWN = 20
_MAX_EXCERPT_CHARS = 1500
_MAX_EXCERPT_PAGES = 3
_FILES_PER_FOLDER = 3
_SUBFOLDERS_SAMPLED = 5
_SAMPLE_CHARS = 300
_TEXT_SUFFIXES = {".txt", ".md"}
_MEMORY_FILENAME = "classification-memory.md"


class VaultError(Exception):
    """A tool call that cannot be answered. The message is meant for the model."""


def _fold(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _folder_line(info: FolderInfo) -> str:
    line = f"- {info.name}/"
    if info.subfolders:
        line += f" (contains: {', '.join(info.subfolders)})"
    if info.description:
        line += f" — {info.description}"
    return line


def _cut(lines: list[str], limit: int, what: str) -> list[str]:
    """Keep as many leading *lines* as fit into *limit* characters, and say what is missing."""
    used = 0
    for i, line in enumerate(lines):
        used += len(line) + 1
        if used > limit:
            return lines[:i] + [f"… {len(lines) - i} more {what} not shown"]
    return lines


class Vault:
    def __init__(
        self,
        root: Path,
        *,
        description_filename: str = "folder-description.md",
        subfolder_preview_count: int = 5,
        hidden: tuple[Path, ...] = (),
    ) -> None:
        """*hidden* files are neither listed nor readable, e.g. the document being sorted."""
        self.root = root
        self._description_filename = description_filename
        self._preview_count = subfolder_preview_count
        self._real_root = root.resolve()
        self._hidden = {p.resolve() for p in hidden}
        self._index: ArchiveSearch | None = None

    # ------------------------------------------------------------------
    # Path handling
    # ------------------------------------------------------------------

    def _visible(self, path: Path) -> bool:
        real = path.resolve()
        return real not in self._hidden and real.is_relative_to(self._real_root)

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _entries(self, folder: Path, *, dirs: bool) -> list[Path]:
        entries = (p for p in folder.iterdir() if (p.is_dir() if dirs else p.is_file()))
        return sorted((p for p in entries if self._visible(p)), key=lambda p: p.name)

    def has_subfolders(self, folder: Path) -> bool:
        return bool(self._entries(folder, dirs=True))

    def _child(self, folder: Path, name: str, *, dirs: bool) -> Path | None:
        entries = self._entries(folder, dirs=dirs)
        return next((p for p in entries if p.name == name), None) or next(
            (p for p in entries if _fold(p.name) == _fold(name)), None
        )

    def resolve_folder(self, raw: str) -> Path:
        """Turn a path from the model into a folder below the root, or raise VaultError."""
        parts = [p for p in raw.strip().replace("\\", "/").split("/") if p.strip() not in ("", ".")]
        if ".." in parts:
            raise VaultError("'..' is not allowed. Give the full path from the archive root.")
        current = self.root
        for i, part in enumerate(parts):
            child = self._child(current, part, dirs=True)
            if child is None:
                if i == 0 and len(parts) > 1 and _fold(part) == _fold(self.root.name):
                    continue  # the model put the archive's own name in front
                raise VaultError(self._not_found(current, part))
            current = child
        return current

    def _not_found(self, folder: Path, name: str) -> str:
        names = [p.name for p in self._entries(folder, dirs=True)]
        where = self.relative(folder)
        message = f"There is no folder '{name}' in '{where}'."
        close = difflib.get_close_matches(name, names, n=3)
        if close:
            message += f" Similar folders there: {', '.join(close)}."
        elif names:
            message += f" Call list_folder with '{where}' to see which folders exist."
        else:
            message += " It has no sub-folders."
        return message

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def overview(self) -> str:
        """The folder tree from the root, as many levels deep as fit into the size limit."""
        best = self._tree(1)
        depth = 1
        while best is not None:
            deeper = self._tree(depth + 1)
            if deeper == best:
                return "All folders of the archive:\n" + ("\n".join(best) or "(none)")
            if deeper is None:
                note = "Deeper folders are not shown, use list_folder to see them."
                return f"The top {depth} folder levels of the archive. {note}\n" + "\n".join(best)
            best, depth = deeper, depth + 1
        return self.list_folder(".")

    def _tree(self, depth: int) -> list[str] | None:
        """Indented folder lines down to *depth*, or None if they get too long."""
        lines: list[str] = []
        used = 0

        def walk(folder: Path, level: int) -> bool:
            nonlocal used
            visible = {p.name for p in self._entries(folder, dirs=True)}
            for info in list_children_with_info(folder, self._description_filename, 0):
                if info.name not in visible:
                    continue
                line = "  " * level + _folder_line(info)
                used += len(line) + 1
                if used > _MAX_LISTING_CHARS:
                    return False
                lines.append(line)
                if level + 1 < depth and not walk(folder / info.name, level + 1):
                    return False
            return True

        return lines if walk(self.root, 0) else None

    def list_folder(self, raw: str) -> str:
        folder = self.resolve_folder(raw)
        visible = {p.name for p in self._entries(folder, dirs=True)}
        infos = [
            info
            for info in list_children_with_info(folder, self._description_filename, self._preview_count)
            if info.name in visible
        ]
        lines = [_folder_line(i) for i in infos]
        if sum(len(line) + 1 for line in lines) > _MAX_LISTING_CHARS:
            lines = [f"- {i.name}/" for i in infos]  # names matter more than details
        folders = _cut(lines, _MAX_LISTING_CHARS, "folders")

        names = [f"- {p.name}" for p in self._documents(folder)]
        files = names[:_MAX_FILES_SHOWN]
        if len(names) > len(files):
            files.append(f"… {len(names) - len(files)} more files not shown")

        return "\n".join([
            f"Folder: {self.relative(folder)}",
            "Sub-folders:", *(folders or ["(none)"]),
            "Files:", *(files or ["(none)"]),
        ])

    def search(self, query: str) -> str:
        matches = self._search_index().search(query)
        if matches is None:
            raise VaultError("No file contains any of these words. Try another number, name or word from the document.")
        return f"Best matches for '{query}', one file per folder:\n{matches}"

    def similar(self, text: str) -> str | None:
        """Existing files that share unusual words with *text*, or None."""
        return self._search_index().similar(text)

    def _search_index(self) -> ArchiveSearch:
        if self._index is None:
            self._index = ArchiveSearch(self.root, lambda p: self._visible(p) and self._is_document(p))
        return self._index

    def read_file(self, raw: str) -> str:
        """The beginning of a file, or of a few files if *raw* is a folder.

        Small models often pass a folder to find out what it holds, so that works too.
        """
        parent, _, name = raw.strip().replace("\\", "/").rstrip("/").rpartition("/")
        folder = self.resolve_folder(parent)
        path = self._child(folder, name, dirs=False)
        if path is not None:
            return self._beginning(path, _MAX_EXCERPT_CHARS)
        if name in ("", ".") or self._child(folder, name, dirs=True):
            return self._read_folder(self.resolve_folder(raw))
        raise VaultError(f"There is no file '{raw}'. {self.list_folder(parent)}")

    def _read_folder(self, folder: Path) -> str:
        files = self._documents(folder)
        if not files:
            samples = self.sample_subfolders(folder)
            if samples:
                return f"{self.relative(folder)} has no files of its own.\n{samples}"
            raise VaultError(f"This folder holds no files to read.\n{self.list_folder(self.relative(folder))}")
        shown = files[-_FILES_PER_FOLDER:]  # names often start with a date, so these are the newest
        head = f"{len(shown)} of {len(files)} files in {self.relative(folder)}:"
        return "\n\n".join([head, *self._beginnings(shown, _MAX_EXCERPT_CHARS // _FILES_PER_FOLDER)])

    def sample_subfolders(self, folder: Path) -> str:
        """The beginning of the last file of each sub-folder, or "" if there is none to show."""
        subfolders = self._entries(folder, dirs=True)
        newest = [files[-1] for files in map(self._documents, subfolders) if files]
        if not newest:
            return ""
        shown = newest[:_SUBFOLDERS_SAMPLED]
        head = f"One file from each of {len(shown)} of its {len(subfolders)} sub-folders:"
        return "\n\n".join([head, *self._beginnings(shown, _SAMPLE_CHARS)])

    def _beginnings(self, paths: list[Path], limit: int) -> list[str]:
        parts = []
        for path in paths:
            try:
                parts.append(self._beginning(path, limit))
            except VaultError as exc:
                parts.append(f"{self.relative(path)}: {exc}")
        return parts

    def _documents(self, folder: Path) -> list[Path]:
        return [p for p in self._entries(folder, dirs=False) if self._is_document(p)]

    def _is_document(self, path: Path) -> bool:
        return path.name not in (self._description_filename, _MEMORY_FILENAME)

    def _beginning(self, path: Path, limit: int) -> str:
        try:
            text = self._excerpt(path)
        except VaultError:
            raise
        except Exception as exc:  # noqa: BLE001 - a broken neighbour must not stop the sorting
            raise VaultError("This file cannot be read.") from exc
        if not text.strip():
            raise VaultError("This file has no readable text, it may be a scan.")
        if len(text) > limit:
            text = text[:limit] + "\n…[truncated]"
        return f"Beginning of {self.relative(path)}:\n{text}"

    @staticmethod
    def _excerpt(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in _TEXT_SUFFIXES:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(_MAX_EXCERPT_CHARS + 1)
        if suffix != ".pdf":
            raise VaultError(f"Files of type '{suffix}' cannot be read. Only PDF, txt and md files can.")
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:_MAX_EXCERPT_PAGES]:
                text = f"{text}\n\n{(page.extract_text() or '').strip()}".strip()
                if len(text) > _MAX_EXCERPT_CHARS:
                    break
        return text
