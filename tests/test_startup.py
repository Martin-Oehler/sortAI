"""Tests for sortai.startup — waiting for late-mounting paths."""
from __future__ import annotations

import threading
from pathlib import Path

from sortai.startup import missing_paths, normalize_timeout, wait_for_paths


class TestMissingPaths:
    def test_empty_when_all_exist(self, tmp_path):
        assert missing_paths([tmp_path]) == []

    def test_reports_only_the_missing_ones(self, tmp_path):
        gone = tmp_path / "nope"
        assert missing_paths([tmp_path, gone]) == [gone]

    def test_deduplicates_preserving_order(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        assert missing_paths([a, b, a]) == [a, b]

    def test_unreachable_drive_counts_as_missing(self, monkeypatch, tmp_path):
        """A disconnected network drive can raise OSError instead of returning False."""
        def boom(self):
            raise OSError(64, "The specified network name is no longer available")

        monkeypatch.setattr(Path, "exists", boom)
        assert missing_paths([tmp_path]) == [tmp_path]


class TestNormalizeTimeout:
    def test_zero_means_forever(self):
        assert normalize_timeout(0) is None
        assert normalize_timeout(0.0) is None

    def test_positive_passes_through(self):
        assert normalize_timeout(12.5) == 12.5


class TestWaitForPaths:
    def test_returns_immediately_without_sleeping(self, tmp_path, monkeypatch):
        slept = []
        monkeypatch.setattr("sortai.startup.time.sleep", lambda d: slept.append(d))

        assert wait_for_paths([tmp_path], timeout=None) == []
        assert slept == []

    def test_zero_timeout_checks_once(self, tmp_path, monkeypatch):
        slept = []
        monkeypatch.setattr("sortai.startup.time.sleep", lambda d: slept.append(d))
        gone = tmp_path / "nope"

        assert wait_for_paths([gone], timeout=0) == [gone]
        assert slept == []

    def test_gives_up_after_timeout(self, tmp_path):
        gone = tmp_path / "nope"
        assert wait_for_paths([gone], timeout=0.05, interval=0.01) == [gone]

    def test_succeeds_when_path_appears_mid_wait(self, tmp_path):
        late = tmp_path / "late"
        timer = threading.Timer(0.05, late.mkdir)
        timer.start()
        try:
            assert wait_for_paths([late], timeout=5, interval=0.01) == []
        finally:
            timer.cancel()

    def test_never_sleeps_past_the_deadline(self, tmp_path, monkeypatch):
        slept = []
        monkeypatch.setattr("sortai.startup.time.sleep", lambda d: slept.append(d))
        gone = tmp_path / "nope"

        wait_for_paths([gone], timeout=0.5, interval=10)
        assert slept and all(d <= 0.5 for d in slept)

    def test_preset_stop_returns_without_waiting(self, tmp_path):
        gone = tmp_path / "nope"
        stop = threading.Event()
        stop.set()

        # timeout=None would otherwise block forever.
        assert wait_for_paths([gone], timeout=None, interval=10, stop=stop) == [gone]

    def test_stop_from_another_thread_aborts_an_endless_wait(self, tmp_path):
        gone = tmp_path / "nope"
        stop = threading.Event()
        result = []

        def run():
            result.append(wait_for_paths([gone], timeout=None, interval=0.01, stop=stop))

        thread = threading.Thread(target=run)
        thread.start()
        stop.set()
        thread.join(timeout=5)
        assert not thread.is_alive(), "wait_for_paths ignored the stop event"
        assert result == [[gone]]

    def test_on_wait_receives_pending_and_elapsed(self, tmp_path):
        gone = tmp_path / "nope"
        calls = []

        wait_for_paths(
            [gone],
            timeout=0.05,
            interval=0.01,
            on_wait=lambda pending, elapsed: calls.append((pending, elapsed)),
        )

        assert calls
        pending, elapsed = calls[0]
        assert pending == [gone]
        assert elapsed >= 0
        assert [c[1] for c in calls] == sorted(c[1] for c in calls)

    def test_on_wait_not_called_when_nothing_is_missing(self, tmp_path):
        calls = []
        wait_for_paths([tmp_path], on_wait=lambda p, e: calls.append(p))
        assert calls == []
