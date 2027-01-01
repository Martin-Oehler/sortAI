"""Word search over the names and the text of the files in the archive.

PDF text is compressed, so a plain grep cannot search it. The extracted text is
kept in memory only: writing it to disk would leave readable copies of private
documents outside the archive, which may be an encrypted volume.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pymupdf

_MAX_PAGES = 3
_MAX_CHARS = 5000
_MAX_FOLDERS = 5
_SNIPPET_CHARS = 120
_SHARED_WORDS_SHOWN = 5

_WORD = re.compile(r"\w+(?:[-./]\w+)*")

# Extracted text by file, valid while size and modification time stay the same.
_text_cache: dict[str, tuple[tuple[int, int], str]] = {}


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _words(text: str) -> set[str]:
    """Searchable words: at least three characters, or a number of two digits."""
    return {w for w in _WORD.findall(_fold(text).replace("_", " ")) if len(w) > 2 or (w.isdigit() and len(w) > 1)}


def _extract(path: Path) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix in (".txt", ".md"):
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(_MAX_CHARS)
        if suffix == ".pdf":
            text = ""
            with pymupdf.open(path) as doc:
                for page in doc:
                    text += page.get_text() + "\n"
                    if page.number + 1 >= _MAX_PAGES or len(text) >= _MAX_CHARS:
                        break
            return text[:_MAX_CHARS]
    except Exception:  # noqa: BLE001 - a broken file can still be found by its name
        pass
    return ""


def _cached_text(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return ""
    version = (stat.st_size, stat.st_mtime_ns)
    cached = _text_cache.get(str(path))
    if cached is None or cached[0] != version:
        cached = _text_cache[str(path)] = (version, _extract(path))
    return cached[1]


@dataclass
class _File:
    folder: str
    name: str
    text: str
    searchable: str
    words: set[str]


class ArchiveSearch:
    def __init__(self, root: Path, include: Callable[[Path], bool]) -> None:
        """Read all files below *root* for which *include* is true. It is also asked about folders."""
        self._files: list[_File] = []
        for current, folders, names in os.walk(root):
            here = Path(current)
            folders[:] = sorted(f for f in folders if include(here / f))
            where = here.relative_to(root).as_posix()
            for name in sorted(names):
                if include(here / name):
                    text = _cached_text(here / name)
                    everything = f"{where}/{name}\n{text}"
                    self._files.append(_File(where, name, text, _fold(everything), _words(everything)))
        self._frequency = Counter(word for f in self._files for word in f.words)

    def _weight(self, files_with_word: int) -> float:
        """Rare words say more about where a document belongs than common ones."""
        return math.log(1 + len(self._files) / files_with_word)

    def search(self, query: str) -> str | None:
        """Folders whose files contain the words of *query*, best first. None if there are none."""
        matches = {}
        for word in _words(query) or {_fold(query.strip())} - {""}:
            files = [i for i, f in enumerate(self._files) if word in f.searchable]
            if files:
                matches[word] = files
        scores: Counter[int] = Counter()
        for files in matches.values():
            for i in files:
                scores[i] += self._weight(len(files))
        rarest_first = sorted(matches, key=lambda w: (len(matches[w]), w))

        def describe(i: int) -> str:
            found = [w for w in rarest_first if i in matches[w]]
            return f"contains {', '.join(found[:_SHARED_WORDS_SHOWN])}{self._snippet(self._files[i], found[0])}"

        return self._by_folder(scores, describe)

    def similar(self, text: str) -> str | None:
        """Folders with the files that have the most unusual words in common with *text*."""
        words = {w for w in _words(text) if w in self._frequency}
        weights = {w: self._weight(self._frequency[w]) for w in words}
        scores: Counter[int] = Counter()
        for i, f in enumerate(self._files):
            shared = words & f.words
            if shared:
                length = math.sqrt(sum(self._weight(self._frequency[w]) ** 2 for w in f.words))
                scores[i] = sum(weights[w] ** 2 for w in shared) / length

        def describe(i: int) -> str:
            shared = sorted(words & self._files[i].words, key=lambda w: (-weights[w], w))
            return f"has in common: {', '.join(shared[:_SHARED_WORDS_SHOWN])}"

        return self._by_folder(scores, describe)

    def _by_folder(self, scores: Counter[int], describe: Callable[[int], str]) -> str | None:
        ranked = sorted(scores, key=lambda i: (-scores[i], self._files[i].folder, self._files[i].name))
        best: dict[str, int] = {}
        for i in ranked:
            best.setdefault(self._files[i].folder, i)
        lines = [f"- {folder}/ → {self._files[i].name} {describe(i)}" for folder, i in list(best.items())[:_MAX_FOLDERS]]
        if len(best) > len(lines):
            lines.append(f"… {len(best) - len(lines)} weaker matches in other folders not shown")
        return "\n".join(lines) or None

    @staticmethod
    def _snippet(f: _File, word: str) -> str:
        text = " ".join(f.text.split())
        at = text.casefold().find(word)
        if at < 0:
            return ""  # found in the path
        start = max(0, at - _SNIPPET_CHARS // 2)
        return f': "…{text[start:start + _SNIPPET_CHARS]}…"'
