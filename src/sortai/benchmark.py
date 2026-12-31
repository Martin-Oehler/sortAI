"""Private benchmark: a frozen set of real documents and repeatable, scored runs.

The benchmark folder is outside the repository and holds private data:

    v1/set.json      documents, their expected folders, and the owner's verdicts
    v1/documents/    copies of the chosen PDFs, named by number
    v1/archive/      the archive without the chosen PDFs. With --names-only, the
                     other documents are empty files: the current sorting reads
                     only their names, but a mode that opens files needs content
    runs/run-001.json  every answer of a run
    private-output.log

A run reads nothing from the live archive, so reorganizing it breaks nothing.
See benchmark_privacy.py for what may be printed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
import traceback
from collections import defaultdict
from datetime import date
from pathlib import Path

import openai

from sortai.benchmark_privacy import (
    BenchmarkError,
    Say,
    checked_summary,
    is_made_up,
    print_summary,
    refuse_claude,
    started_by_claude,
)
from sortai.config import Config
from sortai.folder_navigator import list_children
from sortai.llm_client import LMStudioClient
from sortai.pipeline import ClassificationError, Pipeline

# The deny rules in .claude/settings.json protect folders with this name.
FOLDER_NAME = "sortai-benchmark"
RESULTS_DIR = Path("benchmark-results")  # numbers only, relative to the project root
STAGES = ("reading", "summarizing", "navigating", "naming")
KINDS = ("not_classifiable", "broken_answer", "llm_error", "other")


# ------------------------------------------------------------- benchmark folder

def benchmark_dir(cfg: Config) -> Path:
    if cfg.benchmark_dir is None:
        raise BenchmarkError("Set 'dir' in the [benchmark] section of the config first. See the README.")
    return cfg.benchmark_dir.resolve()


def _check_name(folder: Path, made_up: bool) -> None:
    if folder.name != FOLDER_NAME and not made_up:
        raise BenchmarkError("The benchmark folder must be named " + FOLDER_NAME + ".")


def _check_location(cfg: Config, made_up: bool) -> Path:
    folder = benchmark_dir(cfg)
    _check_name(folder, made_up)
    if any((parent / ".git").exists() for parent in (folder, *folder.parents)):
        raise BenchmarkError("The benchmark folder must not be inside a git repository.")
    for other in (cfg.archive.resolve(), cfg.inbox.resolve()):
        if folder.is_relative_to(other):
            raise BenchmarkError("The benchmark folder must not be inside the archive or the inbox.")
    return folder


def _write_json(path: Path, data: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _numbered(folder: Path, pattern: str) -> dict[int, Path]:
    found = {}
    for path in folder.iterdir() if folder.is_dir() else ():
        match = re.fullmatch(pattern, path.name)
        if match:
            found[int(match.group(1))] = path
    return found


class BenchmarkSet:
    """One frozen version of the set, or the newest one."""

    def __init__(self, folder: Path, version: int | None = None) -> None:
        versions = _numbered(folder, r"v(\d+)")
        if not versions:
            raise BenchmarkError("There is no benchmark set yet. The owner creates it with 'sortai benchmark setup'.")
        self.version = max(versions) if version is None else version
        if self.version not in versions:
            raise BenchmarkError("Version {} of the benchmark set does not exist.", self.version)
        self.path = versions[self.version]
        self.archive = self.path / "archive"
        self.data = json.loads((self.path / "set.json").read_text(encoding="utf-8"))
        self.documents: list[dict] = self.data["documents"]
        _check_name(folder, self.data["made_up"])

    def pdf(self, document: dict) -> Path:
        return self.path / "documents" / f"{document['id']:03}.pdf"

    def save(self) -> None:
        _write_json(self.path / "set.json", self.data)


# --------------------------------------------------------------------- creating

def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _raise(error: OSError) -> None:
    raise error


def _walk(root: Path):
    """os.walk that fails instead of silently skipping unreadable folders."""
    for folder, _dirs, files in os.walk(root, onerror=_raise):
        yield Path(folder), files


def _filed_pdfs(cfg: Config) -> list[Path]:
    """PDFs in the folders of the archive. Those directly in its root are not filed."""
    skipped = [p.resolve() for p in (cfg.inbox, cfg.staging_dir, cfg.rejected_dir)]
    found = []
    for folder, files in _walk(cfg.archive):
        if folder == cfg.archive or any(folder.resolve().is_relative_to(s) for s in skipped):
            continue
        found += [folder / name for name in files if name.lower().endswith(".pdf")]
    return sorted(found)


def _relative_folder(pdf: Path, archive: Path) -> str:
    return pdf.parent.relative_to(archive).as_posix()


def _main_folder(folder: str) -> str:
    return folder.split("/")[0]


def _shares(sizes: dict[str, int], count: int) -> dict[str, int]:
    """Split *count* between main folders: one each, the rest by number of PDFs."""
    shares = dict.fromkeys(sizes, 0)
    for _ in range(min(count, sum(sizes.values()))):
        open_folders = [f for f in sizes if shares[f] < sizes[f]]
        best = max(open_folders, key=lambda f: (shares[f] == 0, sizes[f] / max(shares[f], 1)))
        shares[best] += 1
    return shares


def _choose(pdfs: list[Path], archive: Path, count: int, target: Path, rng: random.Random) -> list[dict]:
    """Copy a random choice of different PDFs to *target* and describe them."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for pdf in pdfs:
        groups[_main_folder(_relative_folder(pdf, archive))].append(pdf)
    shares = _shares({name: len(group) for name, group in groups.items()}, count)
    documents: list[dict] = []
    seen: set[str] = set()
    for name, group in groups.items():
        rng.shuffle(group)
        left = shares[name]
        for pdf in group:
            if not left:
                break
            number = len(documents) + 1
            copy = target / f"{number:03}.pdf"
            shutil.copyfile(pdf, copy)
            digest = _sha256(copy)
            if digest in seen:
                continue  # the next copy overwrites this one
            seen.add(digest)
            left -= 1
            documents.append({
                "id": number,
                "sha256": digest,
                "size": copy.stat().st_size,
                # About 30%, spread over the main folders because the list is grouped by them.
                "part": "final" if number % 10 in (3, 6, 9) else "tuning",
            })
    (target / f"{len(documents) + 1:03}.pdf").unlink(missing_ok=True)
    return documents


def _find_copies(documents: list[dict], pdfs: list[Path]) -> dict[int, list[Path]]:
    """Where each document is filed now, by content. Reads only files of a matching size."""
    by_hash = {d["sha256"]: d["id"] for d in documents}
    sizes = {d["size"] for d in documents}
    found: dict[int, list[Path]] = defaultdict(list)
    for pdf in pdfs:
        if pdf.stat().st_size in sizes:
            number = by_hash.get(_sha256(pdf))
            if number is not None:
                found[number].append(pdf)
    return found


def _check_space(cfg: Config, folder: Path, say: Say) -> None:
    size = sum((f / name).stat().st_size for f, files in _walk(cfg.archive) for name in files)
    folder.mkdir(parents=True, exist_ok=True)
    say("Copying the archive takes {} MB...", round(size / 1e6))
    if size * 1.1 + 1e9 > shutil.disk_usage(folder).free:
        raise BenchmarkError("That is too much for this drive. With --names-only the copy needs almost no space.")


def _freeze_archive(cfg: Config, target: Path, leave_out: set[Path], names_only: bool) -> None:
    """Copy the archive without the benchmark's own documents.

    Finding them in a folder would tell the model where they are filed.
    """
    content = cfg.folder_description_filename.casefold()
    for folder, files in _walk(cfg.archive):
        copy = target / folder.relative_to(cfg.archive)
        copy.mkdir(exist_ok=True)
        for child in list_children(folder):  # includes linked folders, which os.walk may not enter
            (copy / child).mkdir(exist_ok=True)
        for name in files:
            source = folder / name
            if source in leave_out:
                continue
            if names_only and name.casefold() != content and source != cfg.memory_path:
                (copy / name).touch()
            else:
                shutil.copyfile(source, copy / name)


def _new_version(folder: Path) -> tuple[int, Path]:
    version = max(_numbered(folder, r"v(\d+)"), default=0) + 1
    partial = folder / "unfinished"  # renamed at the end, so a version is always complete
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    (partial / "documents").mkdir()
    return version, partial


def _finish(folder: Path, partial: Path, version: int, documents: list[dict], made_up: bool) -> None:
    _write_json(partial / "set.json", {"made_up": made_up, "documents": documents})
    partial.rename(folder / f"v{version}")


def _say_size(say: Say, version: int, documents: list[dict]) -> None:
    final = sum(d["part"] == "final" for d in documents)
    say("Benchmark set version {} is ready: {} documents, {} for tuning and {} held back.",
        version, len(documents), len(documents) - final, final)


def setup(cfg: Config, say: Say, count: int = 100, names_only: bool = False) -> None:
    """Create the first version of the set from the live archive."""
    made_up = is_made_up(cfg.archive)
    refuse_claude(made_up)
    folder = _check_location(cfg, made_up)
    if _numbered(folder, r"v(\d+)"):
        raise BenchmarkError("There is a benchmark set already. 'sortai benchmark refresh' updates it.")
    pdfs = _filed_pdfs(cfg)
    if not pdfs:
        raise BenchmarkError("The archive's folders hold no PDFs.")
    say("Found {} PDFs in the archive's folders.", len(pdfs))
    if not names_only:
        _check_space(cfg, folder, say)
    version, partial = _new_version(folder)
    documents = _choose(pdfs, cfg.archive, count, partial / "documents", random.SystemRandom())
    copies = _find_copies(documents, pdfs)
    for d in documents:
        # The same document in two folders: both count as correct.
        d["filed_in"] = sorted({_relative_folder(p, cfg.archive) for p in copies[d["id"]]})
        d["accepted"], d["rejected"] = list(d["filed_in"]), []
    _freeze_archive(cfg, partial / "archive", {p for paths in copies.values() for p in paths}, names_only)
    _finish(folder, partial, version, documents, made_up)
    _say_size(say, version, documents)
    mains = {_main_folder(_relative_folder(p, cfg.archive)) for p in pdfs}
    covered = {_main_folder(f) for d in documents for f in d["filed_in"]}
    say("It covers {} of {} main folders that hold PDFs.", len(covered), len(mains))


def _renames(documents: list[dict], copies: dict[int, list[Path]], archive: Path) -> set[tuple[str, str]]:
    """Folder renames and moves that explain where the documents went, as path prefixes."""
    found = set()
    for d in documents:
        new = {_relative_folder(p, archive) for p in copies.get(d["id"], ())}
        if len(d["filed_in"]) == 1 and len(new) == 1:
            old_parts, new_parts = d["filed_in"][0].split("/"), new.pop().split("/")
            if old_parts == new_parts:
                continue
            while old_parts and new_parts and old_parts[-1] == new_parts[-1]:
                old_parts.pop()
                new_parts.pop()
            found.add(("/".join(old_parts), "/".join(new_parts)))
    return found


def _moved(folder: str, renames: set[tuple[str, str]], archive: Path) -> str | None:
    """The folder's path after the reorganization, or None if that is not certain."""
    if folder == "." or (archive / folder).is_dir():
        return folder
    options = set()
    for old, new in renames:
        if not old:  # everything moved down into a new folder
            options.add(f"{new}/{folder}")
        elif folder == old or folder.startswith(old + "/"):
            options.add((new + folder[len(old):]).strip("/"))
    options = {o for o in options if o and (archive / o).is_dir()}
    return options.pop() if len(options) == 1 else None


def refresh(cfg: Config, say: Say, names_only: bool = False) -> None:
    """Create a new version: the same documents in today's archive."""
    folder = benchmark_dir(cfg)
    old = BenchmarkSet(folder)
    made_up = is_made_up(cfg.archive) and old.data["made_up"]
    refuse_claude(made_up)
    _check_location(cfg, made_up)
    if not names_only:
        _check_space(cfg, folder, say)
    copies = _find_copies(old.documents, _filed_pdfs(cfg))
    renames = _renames(old.documents, copies, cfg.archive)
    version, partial = _new_version(folder)
    documents, lost_verdicts = [], 0
    for d in old.documents:
        if d["id"] not in copies:
            continue
        filed_in = sorted({_relative_folder(p, cfg.archive) for p in copies[d["id"]]})
        # The owner's verdicts, apart from the places where the document was filed.
        extra = [f for f in d["accepted"] if f not in d["filed_in"]]
        dropped = [f for f in d["filed_in"] if f not in d["accepted"]]
        new_extra = {_moved(f, renames, cfg.archive) for f in extra}
        new_rejected = {_moved(f, renames, cfg.archive) for f in d["rejected"]}
        lost_verdicts += None in new_extra | new_rejected
        new_extra.discard(None)
        new_rejected.discard(None)
        # "The archive is wrong" still holds only for the folder it was said about.
        still_wrong = {_moved(f, renames, cfg.archive) for f in dropped} if new_extra else set()
        accepted = sorted({f for f in filed_in if f not in still_wrong} | new_extra)
        shutil.copyfile(old.pdf(d), partial / "documents" / old.pdf(d).name)
        documents.append({
            **d, "filed_in": filed_in, "accepted": accepted,
            "rejected": sorted(new_rejected - set(accepted)),
        })
    if not documents:
        raise BenchmarkError("None of the benchmark's documents are in the archive's folders any more.")
    _freeze_archive(cfg, partial / "archive", {p for paths in copies.values() for p in paths}, names_only)
    _finish(folder, partial, version, documents, made_up)
    _say_size(say, version, documents)
    moved = sum(d["filed_in"] != n["filed_in"] for n in documents for d in old.documents if d["id"] == n["id"])
    say("{} documents are filed elsewhere than before.", moved)
    say("{} documents were left out, because they are not in the archive any more or were changed.",
        len(old.documents) - len(documents))
    say("Earlier verdicts on {} documents could not be carried over, so the review may ask about them again.", lost_verdicts)
    say("Scores of different versions are not comparable. Run your baseline again.")


# ---------------------------------------------------------------------- running

def _failure_kind(exc: Exception) -> str:
    if isinstance(exc, ClassificationError):
        return "not_classifiable"
    if isinstance(exc, (json.JSONDecodeError, KeyError)):
        return "broken_answer"  # also an answer cut off at max_tokens
    if isinstance(exc, openai.OpenAIError):
        return "llm_error"
    return "other"


def _check_llm(client: LMStudioClient) -> None:
    schema = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
        "additionalProperties": False,
    }
    try:
        client.load_model()
        client.complete_structured('Reply with a short greeting in JSON, e.g. {"message": "Hello!"}', schema)
    except (RuntimeError, OSError, openai.OpenAIError) as exc:
        traceback.print_exc()
        raise BenchmarkError("LM Studio did not answer. Check that its server runs and has the model.") from exc


def _sort_one(pipeline: Pipeline, pdf: Path, archive: Path) -> dict:
    """The pipeline's answer for one document. Private: holds text about it."""
    start = time.perf_counter()
    answer = {"folder": None, "summary": "", "reasons": [], "stage": None, "kind": None, "error": ""}
    try:
        folder, _name, summary, steps = pipeline.run(pdf)
        answer["folder"] = folder.relative_to(archive).as_posix()
        answer["summary"] = summary
        answer["reasons"] = [s["reasoning"] for s in steps if s["stage"] not in ("summarize", "choose_filename")]
    except Exception as exc:  # noqa: BLE001 - one bad document must not end the run
        if isinstance(exc, openai.APIConnectionError) and not isinstance(exc, openai.APITimeoutError):
            raise BenchmarkError("The connection to LM Studio was lost, so this run has no score.") from exc
        answer.update(stage=pipeline.stage, kind=_failure_kind(exc), error=str(exc))
    answer["seconds"] = time.perf_counter() - start
    return answer


def _code_version() -> tuple[str, bool]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "--short=10", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def _prompts_version(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.md")):
        digest.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()[:12]


def _settings(cfg: Config) -> dict:
    code, uncommitted = _code_version()
    llm = cfg.lm_studio
    return {
        "code": code,
        "uncommitted_changes": uncommitted,
        "prompts": _prompts_version(cfg.prompts_dir),
        "model": llm.model,
        "temperature": llm.temperature,
        "max_tokens": llm.max_tokens,
        "use_vision": llm.use_vision,
        "vision_max_pages": llm.vision_max_pages,
        "enable_memory": cfg.enable_memory,
        "max_navigate_depth": cfg.max_navigate_depth,
        "subfolder_preview_count": cfg.subfolder_preview_count,
    }


def run(cfg: Config, say: Say, repeat: int = 1, final: bool = False) -> None:
    """Sort the frozen documents in the frozen archive and print the scores."""
    folder = benchmark_dir(cfg)
    current = BenchmarkSet(folder)
    if final and started_by_claude() and not current.data["made_up"]:
        raise BenchmarkError("Only the owner starts runs on the held-back documents, so that nobody tunes to them.")
    part = "final" if final else "tuning"
    documents = [d for d in current.documents if d["part"] == part]
    if not documents:
        raise BenchmarkError("This part of the benchmark set is empty.")
    cfg = dataclasses.replace(cfg, archive=current.archive, dry_run=True)
    client = LMStudioClient.from_config(cfg)
    _check_llm(client)
    pipeline = Pipeline(cfg, client)
    (folder / "runs").mkdir(exist_ok=True)
    number = max(_numbered(folder / "runs", r"run-(\d+)\.json"), default=0) + 1
    data = {
        "run": number, "date": date.today().isoformat(), "set_version": current.version,
        "part": part, "settings": _settings(cfg), "repeats": [],
    }
    say("Run {}: {} documents, {} time(s).", number, len(documents), repeat)
    for round_number in range(1, repeat + 1):
        answers = {}
        for i, d in enumerate(documents, 1):
            answers[str(d["id"])] = _sort_one(pipeline, current.pdf(d), current.archive)
            if i % 10 == 0 or i == len(documents):
                say("Repeat {}: {} of {} done", round_number, i, len(documents))
        data["repeats"].append(answers)
        _write_json(folder / "runs" / f"run-{number:03}.json", data)  # keeps finished repeats
    score(cfg, say, number)


# ---------------------------------------------------------------------- scoring

def _load_run(folder: Path, number: int) -> dict:
    path = _numbered(folder / "runs", r"run-(\d+)\.json").get(number)
    if path is None:
        raise BenchmarkError("Run {} does not exist.", number)
    return json.loads(path.read_text(encoding="utf-8"))


def outcome(folder: str | None, accepted: list[str]) -> str:
    if folder is None:
        return "no_result"
    if folder in accepted:
        return "correct"
    if any(folder.startswith(a + "/") or a.startswith(folder + "/") for a in accepted):
        return "near"  # one level too high or too deep, on the right branch
    return "wrong"


def _score_repeat(answers: dict, documents: dict[str, dict]) -> dict:
    outcomes = [outcome(a["folder"], documents[i]["accepted"]) for i, a in answers.items()]
    seconds = [a["seconds"] for a in answers.values()]
    return {
        **{name: outcomes.count(name) for name in ("correct", "near", "wrong", "no_result")},
        "right_main_folder": sum(
            a["folder"] is not None
            and _main_folder(a["folder"]) in {_main_folder(f) for f in documents[i]["accepted"]}
            for i, a in answers.items()
        ),
        "seconds_average": round(sum(seconds) / len(seconds), 1),
        "seconds_longest": round(max(seconds), 1),
        **{f"failed_{s}": sum(a["stage"] == s for a in answers.values()) for s in STAGES},
        **{f"failed_{k}": sum(a["kind"] == k for a in answers.values()) for k in KINDS},
    }


def open_disagreements(run_data: dict, documents: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """Answers that differ from the accepted folders and have no verdict yet."""
    found = {}
    for answers in run_data["repeats"]:
        for i, a in answers.items():
            d = documents.get(i)
            if d and a["folder"] is not None and a["folder"] not in d["accepted"] + d["rejected"]:
                found.setdefault((i, a["folder"]), a)
    return found


def _by_id(benchmark_set: BenchmarkSet) -> dict[str, dict]:
    return {str(d["id"]): d for d in benchmark_set.documents}


def summarize_run(folder: Path, number: int) -> dict:
    data = _load_run(folder, number)
    documents = _by_id(BenchmarkSet(folder, data["set_version"]))
    repeats = [_score_repeat(answers, documents) for answers in data["repeats"]]
    count = len(data["repeats"][0])
    changed = sum(
        len({outcome(answers[i]["folder"], documents[i]["accepted"]) for answers in data["repeats"]}) > 1
        for i in data["repeats"][0]
    )
    final_runs = 0
    for n in _numbered(folder / "runs", r"run-(\d+)\.json"):
        other = _load_run(folder, n)
        final_runs += other["part"] == "final" and other["set_version"] == data["set_version"]
    return checked_summary({
        "run": data["run"], "date": data["date"], "set_version": data["set_version"], "part": data["part"],
        "final_runs_so_far": final_runs, "documents": count, **data["settings"],
        "correct_percent": round(100 * sum(r["correct"] for r in repeats) / (count * len(repeats)), 1),
        "changed_between_repeats": changed,
        "disagreements_not_reviewed": len(open_disagreements(data, documents)),
        "repeats": repeats,
    })


def score(cfg: Config, say: Say, number: int) -> None:
    """Print a run's scores and save them, using today's verdicts."""
    summary = summarize_run(benchmark_dir(cfg), number)
    print_summary(summary, say)
    RESULTS_DIR.mkdir(exist_ok=True)
    _write_json(RESULTS_DIR / f"run-{number:03}.json", summary)
    say("Saved as run-{:03}.json in benchmark-results. It holds only what is printed above.", number)


def compare(cfg: Config, say: Say, first: int, second: int) -> None:
    """Compare two runs document by document, which shows small changes better than totals."""
    folder = benchmark_dir(cfg)
    a, b = _load_run(folder, first), _load_run(folder, second)
    if (a["set_version"], a["part"]) != (b["set_version"], b["part"]):
        raise BenchmarkError("These runs used different documents or versions of the set.")
    documents = _by_id(BenchmarkSet(folder, a["set_version"]))

    def share_correct(data: dict, i: str) -> float:
        hits = [outcome(r[i]["folder"], documents[i]["accepted"]) == "correct" for r in data["repeats"]]
        return sum(hits) / len(hits)

    changes = [share_correct(b, i) - share_correct(a, i) for i in a["repeats"][0]]
    better, worse = sum(c > 0 for c in changes), sum(c < 0 for c in changes)
    n = better + worse
    say("From run {} to run {}: {} documents better, {} worse, {} the same.",
        first, second, better, worse, len(changes) - n)
    if not n:
        return
    # Sign test: how often would pure chance give a split at least this uneven?
    chance = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2**n)
    say("Chance alone would give a difference like this in {:.0f}% of cases.", 100 * chance)
    say("So chance is an unlikely explanation." if chance < 0.05 else "So this may well be chance.")
