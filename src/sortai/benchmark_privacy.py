"""What may leave a benchmark run: numbers and a fixed list of settings.

The benchmark works on real, private documents, and an AI agent may start it and
read everything it prints. So nothing is filtered out of the output afterwards.
Instead, only two things can get in: fixed sentences filled with numbers (`say`,
`BenchmarkError`) and the fields listed in `SUMMARY_FIELDS`. Everything else that
is written to the terminal, by sortAI or by a library, goes to a private file.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Callable, Iterator, TextIO

MADE_UP_MARKER = ".made-up-documents"


class BenchmarkError(Exception):
    """A problem to show the user: a fixed sentence, filled with numbers only."""

    def __init__(self, sentence: str, *numbers: float) -> None:
        super().__init__(_fill(sentence, numbers))


def _fill(sentence: str, numbers: tuple) -> str:
    for number in numbers:
        if type(number) not in (int, float):
            raise TypeError("only numbers may be printed")
    return sentence.format(*numbers)


# --------------------------------------------------------------------- agents

def started_by_claude() -> bool:
    """True in a shell of Claude Code, which sets this variable for its commands."""
    return bool(os.environ.get("CLAUDECODE"))


def refuse_claude(made_up: bool) -> None:
    """Stop an agent, unless the documents are made up (verify sandbox, tests)."""
    if started_by_claude() and not made_up:
        raise BenchmarkError(
            "This command shows or handles private documents, so Claude may not run it. "
            "Ask the owner to run it in their own terminal."
        )


def is_made_up(archive: Path) -> bool:
    return (archive / MADE_UP_MARKER).is_file()


# --------------------------------------------------------------------- output

Say = Callable[..., None]


def _on_descriptor(stream: TextIO | None, descriptor: int) -> bool:
    try:
        return stream is not None and stream.fileno() == descriptor
    except (OSError, ValueError):  # replaced by an in-memory stream
        return False


@contextlib.contextmanager
def private_output(log: Path | None) -> Iterator[Say]:
    """Send all output to *log* (or nowhere) and yield the only way to the terminal.

    In a real process the redirection covers the file descriptors, so it includes
    C libraries, and it stays until the process ends, because Python can still
    print errors while it shuts down.
    """
    public, private = sys.stdout, open(log or os.devnull, "a", encoding="utf-8", errors="replace")
    old = sys.stdout, sys.stderr
    if _on_descriptor(sys.stdout, 1):
        sys.stdout.flush()
        public = open(os.dup(1), "w", encoding="ascii", errors="replace")
        os.dup2(private.fileno(), 1)
    if _on_descriptor(sys.stderr, 2):
        sys.stderr.flush()
        os.dup2(private.fileno(), 2)
    sys.stdout = sys.stderr = private

    def say(sentence: str, *numbers: float) -> None:
        public.write(_fill(sentence, numbers) + "\n")
        public.flush()

    try:
        yield say
    finally:
        private.flush()
        sys.stdout, sys.stderr = old


def run_privately(log: Callable[[], Path | None], action: Callable[[Say], None]) -> int:
    """Run *action* and return the exit code. No error text can reach the terminal."""
    path, problem = None, None
    try:
        path = log()
    except Exception as exc:  # noqa: BLE001 - reported below, without its text
        problem = exc
    with private_output(path) as say:
        try:
            if problem is not None:
                raise problem
            action(say)
            return 0
        except BenchmarkError as exc:
            say("Stopped: " + str(exc).replace("{", "(").replace("}", ")"))
        except KeyboardInterrupt:
            say("Stopped by the user.")
        except Exception as exc:  # noqa: BLE001 - its text may quote documents or paths
            traceback.print_exc()
            say("Stopped by an unexpected error of type " + _type_name(exc) + ".")
            if path is not None:
                say("The owner finds the details in private-output.log in the benchmark folder.")
        return 1


def _type_name(exc: BaseException) -> str:
    name = type(exc).__name__
    return name if re.fullmatch(r"[A-Za-z_]{1,60}", name) else "Exception"


# -------------------------------------------------------------------- summary

def _whole(value: object) -> bool:
    return type(value) is int


def _number(value: object) -> bool:
    return type(value) in (int, float)


def _flag(value: object) -> bool:
    return type(value) is bool


def _text(pattern: str) -> Callable[[object], bool]:
    return lambda value: isinstance(value, str) and re.fullmatch(pattern, value) is not None


SCORE_FIELDS = {
    "correct": _whole,
    "near": _whole,
    "wrong": _whole,
    "no_result": _whole,
    "right_main_folder": _whole,
    "seconds_average": _number,
    "seconds_longest": _number,
    "failed_reading": _whole,
    "failed_summarizing": _whole,
    "failed_navigating": _whole,
    "failed_naming": _whole,
    "failed_not_classifiable": _whole,
    "failed_broken_answer": _whole,
    "failed_llm_error": _whole,
    "failed_other": _whole,
}

SUMMARY_FIELDS = {
    "run": _whole,
    "date": _text(r"\d{4}-\d\d-\d\d"),
    "set_version": _whole,
    "part": _text("tuning|final"),
    "final_runs_so_far": _whole,
    "documents": _whole,
    "code": _text(r"[0-9a-f]{7,40}|unknown"),
    "uncommitted_changes": _flag,
    "prompts": _text(r"[0-9a-f]{12}"),
    "model": _text(r"[A-Za-z0-9][A-Za-z0-9._/@:-]{0,99}"),
    "temperature": _number,
    "max_tokens": _whole,
    "use_vision": _flag,
    "vision_max_pages": _whole,
    "enable_memory": _flag,
    "max_navigate_depth": _whole,
    "subfolder_preview_count": _whole,
    "correct_percent": _number,
    "changed_between_repeats": _whole,
    "disagreements_not_reviewed": _whole,
    "repeats": lambda value: isinstance(value, list) and all(
        isinstance(row, dict) and row.keys() == SCORE_FIELDS.keys()
        and all(check(row[name]) for name, check in SCORE_FIELDS.items())
        for row in value
    ),
}


def checked_summary(values: dict) -> dict:
    """Return *values* if it has exactly the allowed fields with allowed values."""
    if values.keys() != SUMMARY_FIELDS.keys():
        raise ValueError("summary has other fields than allowed")
    for name, check in SUMMARY_FIELDS.items():
        if not check(values[name]):
            raise ValueError(f"summary field {name} has a value that is not allowed")
    return values


def print_summary(summary: dict, say: Say) -> None:
    """Print a summary. Field names are fixed, and the values were checked."""
    checked_summary(summary)
    for name, value in summary.items():
        if name != "repeats":
            say(f"{name}: {value}")
    for number, row in enumerate(summary["repeats"], 1):
        say("repeat {}:", number)
        for name, value in row.items():
            say(f"  {name}: {value}")
