"""System tray app: run the dashboard (with inbox watching) without a console.

Installed as the ``sortai-tray`` gui-script (pythonw subsystem — no console
window). Uses argparse instead of click: click's echo helpers break when
sys.stdout is None, which is the case under pythonw before the log redirect
kicks in.
"""

from __future__ import annotations

import argparse
import logging
import signal
import socket
import sys
import threading
import webbrowser
from pathlib import Path

logger = logging.getLogger("sortai.tray")

_ICON_BLUE = (43, 108, 176)

_TITLE_RUNNING = "sortAI Dashboard"
_TITLE_WAITING = "sortAI — waiting for archive…"
_TITLE_UNAVAILABLE = "sortAI — archive unavailable"

# Waiting can last for many minutes (an encrypted vault may need a password
# typed by hand), so log progress on this cadence instead of every poll.
_WAIT_LOG_EVERY = 30.0


def _positive_seconds(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0: {text}")
    return value


def _non_negative_seconds(text: str) -> float:
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {text}")
    return value


def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sortai-tray",
        description="Run the sortAI dashboard from the system tray.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.toml"),
        help="Path to config.toml (default: config/config.toml)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Dashboard port (default: from config or 8765)",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("logs/dashboard.log"),
        help="Rotating log file (default: logs/dashboard.log)",
    )
    parser.add_argument(
        "--wait-timeout",
        type=_non_negative_seconds,
        default=None,
        help="Seconds to wait for the inbox/archive to appear, 0 = forever "
             "(default: from config [startup], else 0)",
    )
    parser.add_argument(
        "--wait-interval",
        type=_positive_seconds,
        default=None,
        help="Seconds between existence checks while waiting (default: from config, else 5)",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Check the inbox/archive once and do not wait for them",
    )
    parser.add_argument(
        "--no-message-box",
        action="store_true",
        help="Never show modal message boxes; log fatal errors instead",
    )
    return parser.parse_args(argv)


def _message_box(text: str, title: str = "sortAI") -> None:
    """Show a native message box (the tray app has no console to print to)."""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, text, title, 0x40)  # MB_ICONINFORMATION
    except (ImportError, AttributeError, OSError):
        logger.error("%s: %s", title, text)


def _notify(icon, text: str, title: str = "sortAI", *, level: int = logging.INFO) -> None:
    """Report a recoverable condition: always logged, ballooned when possible.

    Unlike :func:`_message_box` this never blocks — at logon nobody is there to
    dismiss a modal dialog, and a blocked tray thread means no tray icon.
    """
    logger.log(level, "%s", text)
    if icon is None:
        return
    try:
        icon.notify(text, title)
    except Exception:  # notifications are best-effort; never break startup
        logger.debug("tray notification failed", exc_info=True)


def _resolve_wait(args: argparse.Namespace, cfg) -> "tuple[float | None, float]":
    """Wait timeout/interval: CLI flags win over the config's [startup] section."""
    from sortai.startup import normalize_timeout

    interval = args.wait_interval if args.wait_interval is not None else cfg.startup.wait_interval
    if args.no_wait:
        return 0.0, interval  # check once, never sleep
    configured = args.wait_timeout if args.wait_timeout is not None else cfg.startup.wait_timeout
    return normalize_timeout(configured), interval


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _make_icon():
    """Generate the tray icon: a folder glyph on a blue tile (no package data)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((2, 2, 62, 62), radius=12, fill=_ICON_BLUE)
    # folder: tab + body
    draw.rounded_rectangle((14, 18, 32, 30), radius=3, fill="white")
    draw.rounded_rectangle((14, 24, 50, 48), radius=4, fill="white")
    draw.line((20, 36, 44, 36), fill=_ICON_BLUE, width=3)
    return img


def _start_server(cfg, port: int, url: str):
    """Build and start the dashboard; returns ``(server, thread)``."""
    from sortai.dashboard_server import build_runtime, create_server

    store, port, watcher, pipeline_sem = build_runtime(
        cfg, port=port, watch=True, review_mode=cfg.review_mode
    )
    server = create_server(
        cfg, store, port, watcher=watcher, pipeline_sem=pipeline_sem, uvicorn_log_config=None
    )
    # Non-daemon: the process stays alive until the server shuts down cleanly.
    server_thread = threading.Thread(target=server.run, name="sortai-uvicorn")
    server_thread.start()
    logger.info("dashboard serving at %s (watching %s)", url, cfg.inbox)
    return server, server_thread


def main(argv: "list[str] | None" = None) -> int:
    args = parse_args(argv)

    # First, before anything can fail: under pythonw sys.stdout/sys.stderr are
    # None, so uncaught output must have somewhere to go.
    from sortai.logging_setup import setup_file_logging

    setup_file_logging(args.log_file, redirect_std=True)
    logger.info("sortai-tray starting (config=%s)", args.config)

    def _fatal(text: str, title: str) -> int:
        if args.no_message_box:
            logger.error("%s: %s", title, text)
        else:
            _message_box(text, title)
        return 1

    try:
        import pystray
    except ImportError:
        return _fatal(
            "The tray app needs the optional 'tray' dependencies.\n\n"
            'Install them with:  pip install -e ".[tray]"',
            "sortAI — missing dependencies",
        )

    from sortai.config import Config

    try:
        # require_paths=False: a missing inbox/archive is usually a drive that
        # has not mounted yet, which _bring_up waits for below.
        cfg = Config.load(args.config, require_paths=False)
    except Exception as exc:
        logger.exception("failed to load config %s", args.config)
        return _fatal(f"Could not load {args.config}:\n\n{exc}", "sortAI — config error")

    port = args.port if args.port is not None else cfg.dashboard.port
    url = f"http://localhost:{port}"

    if _port_in_use(port):
        logger.info("port %d already in use — assuming sortAI is running, opening browser", port)
        if not args.no_message_box:
            _message_box(
                f"sortAI already appears to be running on port {port}.\n"
                "Opening the dashboard instead."
            )
        webbrowser.open(url)
        return 0

    from sortai.startup import wait_for_paths

    # Shared between the setup/retry thread and the menu callbacks on the
    # message-loop thread. "busy" is True while a bring-up is waiting or starting,
    # so that only one runs at a time.
    state: dict = {"server": None, "thread": None, "busy": True}
    stop = threading.Event()
    # Held while starting the server and while quitting, so that Quit either sees
    # the new server or prevents it. Otherwise the non-daemon server thread could
    # start after Quit and keep the process alive without an icon.
    start_lock = threading.Lock()

    def _bring_up(icon) -> None:
        """Setup thread: wait for the drives, then start the dashboard."""
        icon.visible = True
        try:
            title = _wait_and_start(icon)
        except Exception as exc:
            logger.exception("failed to start the dashboard")
            _notify(icon, f"Could not start the dashboard: {exc}", level=logging.ERROR)
            title = _TITLE_UNAVAILABLE
        state["busy"] = False
        if stop.is_set():
            return
        icon.title = title
        icon.update_menu()

    def _wait_and_start(icon) -> str:
        """Do the work of :func:`_bring_up`; returns the resulting icon title."""
        timeout, interval = _resolve_wait(args, cfg)
        last_logged = [-_WAIT_LOG_EVERY]

        def _log_progress(pending, elapsed: float) -> None:
            if elapsed - last_logged[0] < _WAIT_LOG_EVERY:
                return
            last_logged[0] = elapsed
            logger.info(
                "waiting for %s (%.0fs elapsed)",
                ", ".join(str(p) for p in pending),
                elapsed,
            )

        missing = wait_for_paths(
            [cfg.inbox, cfg.archive],
            timeout=timeout,
            interval=interval,
            stop=stop,
            on_wait=_log_progress,
        )
        if missing and not stop.is_set():
            _notify(
                icon,
                "Not available: "
                + ", ".join(str(p) for p in missing)
                + ". Use 'Retry now' once the drive is mounted.",
                _TITLE_UNAVAILABLE,
                level=logging.ERROR,
            )
            return _TITLE_UNAVAILABLE

        with start_lock:
            if stop.is_set():
                return _TITLE_UNAVAILABLE
            # Another instance may have started during a long wait.
            port_taken = _port_in_use(port)
            if not port_taken:
                state["server"], state["thread"] = _start_server(cfg, port, url)
        if port_taken:
            _notify(
                icon,
                f"Port {port} is now in use — another sortAI is already running.",
                level=logging.WARNING,
            )
            return _TITLE_UNAVAILABLE
        return _TITLE_RUNNING

    def _open_dashboard(icon, item) -> None:
        # Clicking the icon itself runs this even while the menu item is disabled.
        if state["server"] is None:
            _notify(icon, "The dashboard is not running yet.", icon.title)
            return
        webbrowser.open(url)

    def _retry(icon, item) -> None:
        # Menu callbacks run on the message loop; waiting inline would freeze the
        # icon, so hand the retry to a worker.
        if state["busy"] or state["server"] is not None:
            return
        logger.info("retry requested from tray menu")
        state["busy"] = True
        icon.title = _TITLE_WAITING
        icon.update_menu()
        threading.Thread(target=_bring_up, args=(icon,), daemon=True, name="sortai-retry").start()

    def _quit(icon, item) -> None:
        logger.info("quit requested from tray menu")
        stop.set()  # releases a setup thread parked in wait_for_paths
        with start_lock:
            server = state["server"]
        if server is not None:
            # handle_exit flushes SSE clients and sets should_exit (thread-safe).
            server.handle_exit(signal.SIGINT, None)
        icon.stop()

    icon = pystray.Icon(
        "sortai",
        _make_icon(),
        _TITLE_WAITING,
        menu=pystray.Menu(
            pystray.MenuItem(
                "Open Dashboard",
                _open_dashboard,
                default=True,
                enabled=lambda item: state["server"] is not None,
            ),
            pystray.MenuItem(
                "Retry now",
                _retry,
                visible=lambda item: not state["busy"] and state["server"] is None,
            ),
            pystray.MenuItem("Quit", _quit),
        ),
    )

    # pystray owns the Win32 message loop on the main thread and runs `setup` on
    # its own thread, so the icon appears immediately — even while we are still
    # waiting for a drive to mount.
    icon.run(setup=_bring_up)

    stop.set()
    with start_lock:
        server = state["server"]
        server_thread = state["thread"]
    if server is not None and server_thread is not None:
        server_thread.join(timeout=10)
        if server_thread.is_alive():
            server.handle_exit(signal.SIGINT, None)  # second call sets force_exit
            server_thread.join(timeout=10)
    logger.info("sortai-tray exited")
    return 0


if __name__ == "__main__":
    sys.exit(main())
