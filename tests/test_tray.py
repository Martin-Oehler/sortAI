"""Tests for sortai.tray — headless helpers plus the startup sequence."""
from __future__ import annotations

import logging
import socket
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sortai.tray import (
    _TITLE_RUNNING,
    _TITLE_UNAVAILABLE,
    _TITLE_WAITING,
    _notify,
    _port_in_use,
    _resolve_wait,
    main,
    parse_args,
)


class TestParseArgs:
    def test_defaults(self):
        args = parse_args([])
        assert args.config == Path("config/config.toml")
        assert args.port is None
        assert args.log_file == Path("logs/dashboard.log")
        assert args.wait_timeout is None
        assert args.wait_interval is None
        assert args.no_wait is False
        assert args.no_message_box is False

    def test_overrides(self):
        args = parse_args(
            ["--config", "other.toml", "--port", "9000", "--log-file", "x/y.log"]
        )
        assert args.config == Path("other.toml")
        assert args.port == 9000
        assert args.log_file == Path("x/y.log")

    def test_wait_overrides(self):
        args = parse_args(["--wait-timeout", "90", "--wait-interval", "2", "--no-message-box"])
        assert args.wait_timeout == 90.0
        assert args.wait_interval == 2.0
        assert args.no_message_box is True

    @pytest.mark.parametrize(
        "flag, value",
        [("--wait-interval", "0"), ("--wait-interval", "-1"), ("--wait-timeout", "-1")],
    )
    def test_rejects_values_that_would_busy_loop(self, flag, value):
        with pytest.raises(SystemExit):
            parse_args([f"{flag}={value}"])


def _cfg(wait_timeout: float = 0.0, wait_interval: float = 5.0):
    from sortai.config import StartupConfig

    return types.SimpleNamespace(
        startup=StartupConfig(wait_timeout=wait_timeout, wait_interval=wait_interval)
    )


class TestResolveWait:
    def test_config_zero_means_forever(self):
        timeout, interval = _resolve_wait(parse_args([]), _cfg())
        assert timeout is None
        assert interval == 5.0

    def test_config_values_are_used(self):
        timeout, interval = _resolve_wait(parse_args([]), _cfg(120, 2))
        assert (timeout, interval) == (120, 2)

    def test_cli_beats_config(self):
        args = parse_args(["--wait-timeout", "30", "--wait-interval", "1"])
        assert _resolve_wait(args, _cfg(120, 2)) == (30.0, 1.0)

    def test_no_wait_checks_once(self):
        timeout, interval = _resolve_wait(parse_args(["--no-wait"]), _cfg(120, 2))
        assert timeout == 0.0
        assert interval == 2


class TestNotify:
    def test_balloons_and_logs(self, caplog):
        icon = MagicMock()
        with caplog.at_level(logging.INFO, logger="sortai.tray"):
            _notify(icon, "drive is late", "sortAI")
        icon.notify.assert_called_once_with("drive is late", "sortAI")
        assert "drive is late" in caplog.text

    def test_logs_only_without_an_icon(self, caplog):
        with caplog.at_level(logging.ERROR, logger="sortai.tray"):
            _notify(None, "boom", level=logging.ERROR)
        assert "boom" in caplog.text

    def test_survives_a_failing_notification(self, caplog):
        icon = MagicMock()
        icon.notify.side_effect = RuntimeError("no notification support")
        with caplog.at_level(logging.INFO, logger="sortai.tray"):
            _notify(icon, "still logged")
        assert "still logged" in caplog.text


class TestPortInUse:
    def test_true_for_bound_listening_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            assert _port_in_use(port) is True

    def test_false_for_closed_port(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        assert _port_in_use(port) is False


class TestMakeIcon:
    def test_generates_64px_image(self):
        pytest.importorskip("PIL")
        from sortai.tray import _make_icon

        img = _make_icon()
        assert img.size == (64, 64)
        assert img.mode == "RGBA"


# ---------------------------------------------------------------------------
# main() — the logon startup sequence
# ---------------------------------------------------------------------------

class _FakeIcon:
    """Stand-in for pystray.Icon that runs `setup` inline, as pystray does."""

    instances: "list[_FakeIcon]" = []

    def __init__(self, name, image, title, menu=None):
        self.name = name
        self.title = title
        self.menu = menu
        self.visible = False
        self.notifications: list[tuple] = []
        self.setup_called = False
        self.stopped = False
        self.menu_updates = 0
        _FakeIcon.instances.append(self)

    def run(self, setup=None):
        if setup is not None:
            self.setup_called = True
            setup(self)

    def notify(self, message, title=None):
        self.notifications.append((message, title))

    def update_menu(self):
        self.menu_updates += 1

    def stop(self):
        self.stopped = True


class _FakeMenuItem:
    def __init__(self, text, action=None, default=False, enabled=True, visible=True):
        self.text = text
        self.action = action
        self.default = default
        self._enabled = enabled
        self._visible = visible

    @property
    def enabled(self):
        return self._enabled(self) if callable(self._enabled) else self._enabled

    @property
    def visible(self):
        return self._visible(self) if callable(self._visible) else self._visible


@pytest.fixture
def fake_pystray(monkeypatch):
    """Install a fake pystray module and reset captured icons."""
    pytest.importorskip("PIL")
    _FakeIcon.instances = []
    module = types.ModuleType("pystray")
    module.Icon = _FakeIcon
    module.MenuItem = _FakeMenuItem
    module.Menu = lambda *items: list(items)
    monkeypatch.setitem(sys.modules, "pystray", module)
    return module


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _write_config(tmp_path: Path, archive: Path, inbox: Path) -> Path:
    toml = tmp_path / "config.toml"
    toml.write_text(
        f'inbox = {str(inbox)!r}\n'
        f'archive = {str(archive)!r}\n'
        f'log_file = {str(tmp_path / "logs" / "sortai.jsonl")!r}\n'
        f'[lm_studio]\nmodel = "test-model"\n',
        encoding="utf-8",
    )
    return toml


def _menu_item(icon, text):
    return next(item for item in icon.menu if item.text == text)


class TestMainWithMissingArchive:
    """Regression: a not-yet-mounted archive must not kill the tray at logon."""

    def test_icon_appears_and_dashboard_is_not_started(
        self, tmp_path, fake_pystray, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        toml = _write_config(tmp_path, archive=tmp_path / "not-mounted", inbox=inbox)

        started = MagicMock()
        monkeypatch.setattr("sortai.tray._start_server", started)
        boxes = []
        monkeypatch.setattr("sortai.tray._message_box", lambda *a, **k: boxes.append(a))

        rc = main([
            "--config", str(toml),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--port", str(_free_port()),
            "--no-wait",
        ])

        assert rc == 0, "main must not report failure for a late drive"
        icon = _FakeIcon.instances[-1]
        assert icon.setup_called, "the tray icon was never brought up"
        assert icon.visible is True
        assert icon.title == _TITLE_UNAVAILABLE
        started.assert_not_called()
        assert boxes == [], "a modal box at logon has nobody to dismiss it"
        assert any("not-mounted" in msg for msg, _ in icon.notifications)

    def test_open_dashboard_disabled_and_retry_offered(
        self, tmp_path, fake_pystray, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        toml = _write_config(tmp_path, archive=tmp_path / "not-mounted", inbox=inbox)
        monkeypatch.setattr("sortai.tray._start_server", MagicMock())

        main([
            "--config", str(toml),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--port", str(_free_port()),
            "--no-wait",
        ])

        icon = _FakeIcon.instances[-1]
        assert _menu_item(icon, "Open Dashboard").enabled is False
        assert _menu_item(icon, "Retry now").visible is True

    def test_starts_the_dashboard_once_the_archive_appears(
        self, tmp_path, fake_pystray, monkeypatch
    ):
        """The mount finishing mid-wait is the real-world happy path."""
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        archive = tmp_path / "late-archive"
        toml = _write_config(tmp_path, archive=archive, inbox=inbox)

        server, thread = MagicMock(), MagicMock()
        thread.is_alive.return_value = False
        monkeypatch.setattr("sortai.tray._start_server", MagicMock(return_value=(server, thread)))

        # Mount the drive on the first poll.
        real_wait = __import__("sortai.startup", fromlist=["wait_for_paths"]).wait_for_paths

        def mount_then_wait(paths, **kwargs):
            archive.mkdir(exist_ok=True)
            return real_wait(paths, **kwargs)

        monkeypatch.setattr("sortai.startup.wait_for_paths", mount_then_wait)

        rc = main([
            "--config", str(toml),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--port", str(_free_port()),
            "--wait-timeout", "5", "--wait-interval", "0.01",
        ])

        assert rc == 0
        icon = _FakeIcon.instances[-1]
        assert icon.title == _TITLE_RUNNING
        assert _menu_item(icon, "Open Dashboard").enabled is True
        assert _menu_item(icon, "Retry now").visible is False


class TestMainHappyPath:
    def test_starts_immediately_when_paths_exist(self, tmp_path, fake_pystray, monkeypatch):
        inbox = tmp_path / "inbox"
        archive = tmp_path / "archive"
        inbox.mkdir()
        archive.mkdir()
        toml = _write_config(tmp_path, archive=archive, inbox=inbox)

        server, thread = MagicMock(), MagicMock()
        thread.is_alive.return_value = False
        start = MagicMock(return_value=(server, thread))
        monkeypatch.setattr("sortai.tray._start_server", start)

        rc = main([
            "--config", str(toml),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--port", str(_free_port()),
        ])

        assert rc == 0
        start.assert_called_once()
        icon = _FakeIcon.instances[-1]
        assert icon.title == _TITLE_RUNNING
        thread.join.assert_called()

    def test_quit_stops_the_server_and_the_icon(self, tmp_path, fake_pystray, monkeypatch):
        inbox = tmp_path / "inbox"
        archive = tmp_path / "archive"
        inbox.mkdir()
        archive.mkdir()
        toml = _write_config(tmp_path, archive=archive, inbox=inbox)

        server, thread = MagicMock(), MagicMock()
        thread.is_alive.return_value = False
        monkeypatch.setattr("sortai.tray._start_server", MagicMock(return_value=(server, thread)))

        main([
            "--config", str(toml),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--port", str(_free_port()),
        ])

        icon = _FakeIcon.instances[-1]
        _menu_item(icon, "Quit").action(icon, None)
        assert icon.stopped is True
        server.handle_exit.assert_called()

    def test_initial_title_says_waiting(self, tmp_path, fake_pystray, monkeypatch):
        """Before setup runs, the icon must already exist with a waiting tooltip."""
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        toml = _write_config(tmp_path, archive=tmp_path / "gone", inbox=inbox)
        monkeypatch.setattr("sortai.tray._start_server", MagicMock())

        titles = []
        original_init = _FakeIcon.__init__

        def record_init(self, name, image, title, menu=None):
            titles.append(title)
            original_init(self, name, image, title, menu)

        monkeypatch.setattr(_FakeIcon, "__init__", record_init)
        main([
            "--config", str(toml),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--port", str(_free_port()),
            "--no-wait",
        ])
        assert titles == [_TITLE_WAITING]


class TestMainFatalErrors:
    def test_broken_config_still_fails_fast(self, tmp_path, fake_pystray, monkeypatch):
        """A genuinely invalid config is not something waiting can fix."""
        toml = tmp_path / "config.toml"
        toml.write_text('inbox = "a"\narchive = "b"\n[lm_studio]\nmodel = ""\n', encoding="utf-8")
        monkeypatch.setattr("sortai.tray._start_server", MagicMock())

        rc = main([
            "--config", str(toml),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--no-message-box",
        ])
        assert rc == 1
        assert _FakeIcon.instances == []

    def test_missing_config_file_fails_fast(self, tmp_path, fake_pystray, monkeypatch):
        monkeypatch.setattr("sortai.tray._start_server", MagicMock())
        rc = main([
            "--config", str(tmp_path / "nope.toml"),
            "--log-file", str(tmp_path / "logs" / "dashboard.log"),
            "--no-message-box",
        ])
        assert rc == 1


# ---------------------------------------------------------------------------
# Menu clicks while the setup thread is still running
# ---------------------------------------------------------------------------

class _ThreadedIcon(_FakeIcon):
    """Runs `setup` on its own thread and blocks until stop(), as pystray does."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._done = threading.Event()

    def run(self, setup=None):
        thread = threading.Thread(target=setup, args=(self,), daemon=True)
        thread.start()
        self._done.wait(10)

    def stop(self):
        super().stop()
        self._done.set()


def _wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


class TestMenuDuringStartup:
    @pytest.fixture
    def launch(self, tmp_path, fake_pystray, monkeypatch):
        """Start main() on a thread; returns (icon, thread, archive)."""
        fake_pystray.Icon = _ThreadedIcon
        threads = []

        def _launch(start_server, *flags, mounted=False):
            monkeypatch.setattr("sortai.tray._start_server", start_server)
            inbox, archive = tmp_path / "inbox", tmp_path / "archive"
            inbox.mkdir()
            if mounted:
                archive.mkdir()
            toml = _write_config(tmp_path, archive=archive, inbox=inbox)
            argv = [
                "--config", str(toml),
                "--log-file", str(tmp_path / "logs" / "dashboard.log"),
                "--port", str(_free_port()),
                "--wait-interval", "0.05",
                *flags,
            ]
            thread = threading.Thread(target=main, args=(argv,), daemon=True)
            thread.start()
            threads.append(thread)
            assert _wait_until(lambda: _FakeIcon.instances and _FakeIcon.instances[-1].visible)
            return _FakeIcon.instances[-1], thread, archive

        yield _launch
        for icon in _FakeIcon.instances:
            icon.stop()
        for thread in threads:
            thread.join(timeout=5)

    @staticmethod
    def _server():
        server, thread = MagicMock(), MagicMock()
        thread.is_alive.return_value = False
        return server, thread

    def test_retry_is_not_offered_and_does_nothing_while_waiting(self, launch):
        """A second bring-up would start a second server on the same port."""
        def slow_start(*args):
            time.sleep(0.2)
            return self._server()

        start = MagicMock(side_effect=slow_start)
        icon, _, archive = launch(start)
        retry = _menu_item(icon, "Retry now")
        assert retry.visible is False
        retry.action(icon, None)  # a menu that was already open can still fire

        archive.mkdir()
        assert _wait_until(lambda: icon.title == _TITLE_RUNNING)
        time.sleep(0.4)
        assert start.call_count == 1

    def test_retry_starts_the_dashboard_after_the_wait_gave_up(self, launch):
        start = MagicMock(return_value=self._server())
        icon, _, archive = launch(start, "--no-wait")
        assert _wait_until(lambda: _menu_item(icon, "Retry now").visible)

        archive.mkdir()
        _menu_item(icon, "Retry now").action(icon, None)
        assert _wait_until(lambda: icon.title == _TITLE_RUNNING)
        start.assert_called_once()

    def test_quit_while_the_server_is_starting_stops_it(self, launch):
        """Otherwise its non-daemon thread outlives the icon."""
        starting = threading.Event()
        server, server_thread = self._server()

        def slow_start(*args):
            starting.set()
            time.sleep(0.2)
            return server, server_thread

        icon, thread, _ = launch(slow_start, mounted=True)
        assert starting.wait(5)
        _menu_item(icon, "Quit").action(icon, None)
        thread.join(timeout=5)
        assert not thread.is_alive()
        server.handle_exit.assert_called()

    def test_quit_while_waiting_never_starts_the_server(self, launch):
        start = MagicMock(return_value=self._server())
        icon, thread, archive = launch(start)
        _menu_item(icon, "Quit").action(icon, None)
        archive.mkdir()
        thread.join(timeout=5)
        assert not thread.is_alive()
        time.sleep(0.2)
        start.assert_not_called()

    def test_clicking_the_icon_while_waiting_does_not_open_a_dead_page(
        self, launch, monkeypatch
    ):
        opened = MagicMock()
        monkeypatch.setattr("sortai.tray.webbrowser.open", opened)
        icon, _, _ = launch(MagicMock(return_value=self._server()))
        # pystray runs the default item's action on click, even if it is disabled.
        _menu_item(icon, "Open Dashboard").action(icon, None)
        opened.assert_not_called()
        assert any("not running yet" in msg for msg, _ in icon.notifications)
