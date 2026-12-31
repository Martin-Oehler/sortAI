"""Wait for late-mounting paths.

The archive and inbox often live on drives that are not ready the moment the
autostart app launches: encrypted virtual drives (Cryptomator), network shares,
cloud-sync folders. At logon these mount *after* the Startup shortcut fires, so
a plain existence check turns a transient condition into a fatal error.

Stdlib only — polling with ``threading.Event.wait`` matches the idiom already
used by :mod:`sortai.watcher`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

# None means "wait forever": an encrypted vault may need a password typed by
# hand, so there is no sensible upper bound. (In config.toml the user-facing
# spelling for this is ``wait_timeout = 0``; callers normalise it.)
DEFAULT_WAIT_TIMEOUT: "float | None" = None
DEFAULT_WAIT_INTERVAL = 5.0


def path_exists(path: Path) -> bool:
    """``path.exists()`` that treats an unreachable drive as "not there"."""
    try:
        return path.exists()
    except OSError:
        # A disconnected network drive can raise instead of returning False.
        return False


def normalize_timeout(configured: float) -> "float | None":
    """Translate a config ``wait_timeout`` (0 = forever) into a function timeout."""
    return None if configured <= 0 else configured


def missing_paths(paths: "Iterable[Path]") -> "list[Path]":
    """The subset of *paths* that do not exist, in order, without duplicates."""
    seen: set[Path] = set()
    missing: list[Path] = []
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        if not path_exists(path):
            missing.append(path)
    return missing


def wait_for_paths(
    paths: "Iterable[Path]",
    *,
    timeout: "float | None" = DEFAULT_WAIT_TIMEOUT,
    interval: float = DEFAULT_WAIT_INTERVAL,
    stop: "threading.Event | None" = None,
    on_wait: "Callable[[list[Path], float], None] | None" = None,
) -> "list[Path]":
    """Poll until every path in *paths* exists.

    Returns the paths that are still missing — an empty list means success.

    *timeout* of None waits forever; 0 checks once and returns immediately. Set
    *stop* to abort from another thread; the call then returns the paths
    outstanding at that moment. *on_wait* is invoked as
    ``on_wait(pending, elapsed)`` once per unsuccessful poll, before sleeping —
    callers throttle their own logging.
    """
    pending = missing_paths(paths)
    if not pending:
        return []

    started = time.monotonic()
    forever = timeout is None

    while True:
        if stop is not None and stop.is_set():
            return pending

        elapsed = time.monotonic() - started
        if on_wait is not None:
            on_wait(pending, elapsed)

        if forever:
            delay = interval
        else:
            remaining = timeout - elapsed  # type: ignore[operator]
            if remaining <= 0:
                return pending
            delay = min(interval, remaining)

        if stop is not None:
            if stop.wait(delay):
                return pending
        else:
            time.sleep(delay)

        pending = missing_paths(paths)
        if not pending:
            return []
