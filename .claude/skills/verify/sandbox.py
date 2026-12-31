"""Isolated sortAI sandbox for end-to-end verification. See SKILL.md.

Standard library only. Everything a sandboxed sortAI reads or writes as data
(config, inbox, archive, staging, rejected, logs, queue, memory) lives in one
temporary folder. The code and prompts come from the checkout this script is in.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PREFIX = "sortai-verify-"
STATE = "sandbox.json"
SAMPLES = ("bank_letter.pdf", "bank_statement.pdf", "mobile_invoice.pdf")
ARCHIVE = {
    "bank": "Everything sent by a bank.",
    "bank/letters": "Notices and letters from the bank.",
    "bank/statements": "Periodic account statements.",
    "invoices": "Invoices from suppliers and service providers.",
}


# --------------------------------------------------------------- LLM stand-in

# Text found in a sample -> (summary, folders to walk, file name)
_ANSWERS = {
    "Account Statement": ("Stub: bank statement.", ("bank", "statements"), "stub_bank_statement"),
    "Important Notice": ("Stub: letter from the bank.", ("bank", "letters"), "stub_bank_letter"),
    "Invoice No": ("Stub: phone invoice.", ("invoices",), "stub_phone_invoice"),
}
_UNKNOWN = ("Stub: unknown document.", (), "stub_document")


def stub_answer(prompt: str, schema: dict) -> dict:
    """Answer one structured request, telling the stages apart by their schema."""
    props = schema["properties"]
    summary, _, _ = next(
        (answer for text, answer in _ANSWERS.items() if text in prompt), _UNKNOWN
    )
    if "can_classify" in props:
        return {"can_classify": True, "summary": summary, "reason": ""}
    if "should_learn" in props:
        return {"reasoning": "stub", "should_learn": True, "rule": "Stub rule from a correction."}
    if "rules" in props:
        return {"reasoning": "stub", "rules": ["Stub rule from a correction."]}
    if "message" in props:
        return {"message": "Hello from the stub."}
    raise ValueError(f"stub does not know this schema, teach stub_answer(): {sorted(props)}")


def stub_tool_call(messages: list) -> dict:
    """Play the filing agent: open the known folders one by one, then file the document."""
    prompt = messages[0]["content"]
    if isinstance(prompt, list):  # vision mode: text part plus images
        prompt = prompt[0]["text"]
    _, folders, filename = next((a for text, a in _ANSWERS.items() if text in prompt), _UNKNOWN)
    hint = prompt.partition("**User hint:**")[2].lower()  # empty without a hint
    hinted = next((f for f in ARCHIVE if f in hint), None)
    folders = tuple(hinted.split("/")) if hinted else folders
    opened = sum(m["role"] == "tool" for m in messages)
    if opened < len(folders):
        return {"name": "list_folder", "arguments": {"analysis": "stub", "path": "/".join(folders[: opened + 1])}}
    return {"name": "file_document", "arguments": {
        "analysis": "stub", "folder": "/".join(folders) or ".", "filename": filename,
    }}


class _StubHandler(BaseHTTPRequestHandler):
    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._reply(200, {"models": [{"key": "stub", "loaded_instances": [{}]}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            return self._reply(200, {})
        if "tools" in body:
            call = stub_tool_call(body["messages"])
            function = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
            message = {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{len(body['messages'])}", "type": "function", "function": function}
            ]}
            return self._completion(message, "tool_calls")
        content = body["messages"][-1]["content"]
        if isinstance(content, list):  # vision mode: text part plus images
            content = content[0]["text"]
        try:
            answer = stub_answer(content, body["response_format"]["json_schema"]["schema"])
        except (KeyError, ValueError) as exc:
            return self._reply(400, {"error": {"message": str(exc)}})
        self._completion({"role": "assistant", "content": json.dumps(answer)}, "stop")

    def _completion(self, message: dict, finish_reason: str) -> None:
        self._reply(200, {
            "id": "stub", "object": "chat.completion", "created": 0, "model": "stub",
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
        })

    def log_message(self, *args) -> None:
        pass


# -------------------------------------------------------------------- helpers

def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _open(raw: str) -> "tuple[Path, dict]":
    """Resolve a sandbox folder and refuse anything that is not one."""
    box = Path(raw).resolve()
    if not box.name.startswith(PREFIX) or not (box / STATE).is_file():
        sys.exit(f"Not a sandbox created by this script: {box}")
    return box, json.loads((box / STATE).read_text(encoding="utf-8"))


def _check_isolated(box: Path) -> None:
    """The config may have been edited for a test; every data path must stay inside."""
    raw = tomllib.loads((box / "config.toml").read_text(encoding="utf-8"))
    dash = raw["dashboard"]
    for path in (raw["inbox"], raw["archive"], raw["log_file"], dash["staging_dir"], dash["rejected_dir"]):
        if not (box / path).resolve().is_relative_to(box):
            sys.exit(f"Refusing to run: {path} in {box / 'config.toml'} is outside the sandbox")


def _env() -> dict:
    # PYTHONPATH beats the editable install, which may point at another checkout.
    return {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}


def _start_stub(state: dict) -> None:
    port = state["stub_port"]
    if port and not _listening(port):
        server = ThreadingHTTPServer(("127.0.0.1", port), _StubHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()


def _production_root() -> Path:
    """The main checkout, also when this script runs from a linked worktree."""
    out = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(out).parent


def _snapshot(root: Path) -> "dict | None":
    """Size and mtime of what production writes. Reads metadata only."""
    config = root / "config" / "config.toml"
    if not config.is_file():
        return None
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    dash = raw.get("dashboard", {})
    inbox = root / raw["inbox"]
    logs = (root / raw.get("log_file", "logs/sortai.jsonl")).parent
    files = [config, root / raw["archive"] / "classification-memory.md"]
    for folder in (
        logs, inbox,
        root / dash.get("staging_dir", inbox.parent / "_review"),
        root / dash.get("rejected_dir", inbox.parent / "_rejected"),
    ):
        if folder.is_dir():
            files += [p for p in folder.iterdir() if p.is_file()]
    seen = {}
    for path in files:
        if path.exists() and not path.name.startswith("dashboard.log"):
            stat = path.stat()
            seen[str(path)] = [stat.st_size, stat.st_mtime_ns]
    return {"files": seen, "dashboard_up": _listening(dash.get("port", 8765))}


# ------------------------------------------------------------------- commands

def create(args: argparse.Namespace) -> None:
    box = Path(tempfile.mkdtemp(prefix=PREFIX)).resolve()
    for name in ("inbox", "samples", "review", "rejected", "logs"):
        (box / name).mkdir()
    for folder, description in ARCHIVE.items():
        (box / "archive" / folder).mkdir(parents=True)
        (box / "archive" / folder / "folder-description.md").write_text(description, encoding="utf-8")
    for name in SAMPLES:  # from git, so moved or edited fixtures do not matter
        pdf = subprocess.run(
            ["git", "show", f"HEAD:tests/fixtures/inbox/{name}"], cwd=REPO, capture_output=True, check=True
        ).stdout
        (box / "samples" / name).write_bytes(pdf)

    port, stub_port = _free_port(), None
    if args.llm == "stub":
        stub_port = _free_port()
        llm = f'base_url = "http://127.0.0.1:{stub_port}"\nmodel = "stub"\n'
    else:
        # A TTL lets LM Studio load on demand and evict again, as production does.
        llm = f'base_url = "http://localhost:1234"\nmodel = "{args.model}"\nmodel_ttl = 300\n'
    b = box.as_posix()
    (box / "config.toml").write_text(
        f'inbox = "{b}/inbox"\narchive = "{b}/archive"\n'
        f'prompts_dir = "{(REPO / "prompts").as_posix()}"\nlog_file = "{b}/logs/sortai.jsonl"\n'
        f'review_mode = {"false" if args.no_review else "true"}\n\n'
        f"[lm_studio]\n{llm}\n"
        f'[dashboard]\nport = {port}\nauto_open_browser = false\n'
        f'staging_dir = "{b}/review"\nrejected_dir = "{b}/rejected"\n',
        encoding="utf-8",
    )
    root = Path(args.production).resolve() if args.production else _production_root()
    state = {"port": port, "stub_port": stub_port, "production_root": str(root), "production": _snapshot(root)}
    (box / STATE).write_text(json.dumps(state), encoding="utf-8")
    print(f"Sandbox:    {b}\nDashboard:  http://localhost:{port} (after 'serve')\nCode:       {REPO / 'src'}")
    print("Production: " + (f"recorded from {root}" if state["production"] else f"no config in {root}, 'check' will not work"))


def run(args: argparse.Namespace) -> None:
    box, state = _open(args.sandbox)
    if any(a.startswith("--config") for a in args.args):
        sys.exit("Do not pass --config: the sandbox config is always used")
    _check_isolated(box)
    _start_stub(state)
    cmd = [sys.executable, "-m", "sortai", "--config", str(box / "config.toml"), *args.args]
    sys.exit(subprocess.run(cmd, cwd=box, env=_env()).returncode)


def serve(args: argparse.Namespace) -> None:
    box, state = _open(args.sandbox)
    _check_isolated(box)
    if _listening(state["port"]):
        sys.exit(f"Port {state['port']} is already in use, is this sandbox already served?")
    stop_file = box / "stop"
    stop_file.unlink(missing_ok=True)
    _start_stub(state)
    config = str(box / "config.toml")
    if args.tray:
        cmd = [sys.executable, "-m", "sortai.tray", "--no-message-box", "--config", config]
        cmd += ["--log-file", str(box / "logs" / "dashboard.log")]
    else:
        cmd = [sys.executable, "-m", "sortai", "--config", config, "dashboard", "--no-browser"]
        cmd += [] if args.no_watch else ["--watch"]
    child = subprocess.Popen(cmd, cwd=box, env=_env())
    try:
        while child.poll() is None and not stop_file.exists():
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    if child.poll() is not None:
        sys.exit(f"sortAI exited on its own with code {child.returncode}")
    child.terminate()  # only ever the process started above
    child.wait(timeout=15)
    stop_file.unlink(missing_ok=True)
    print("Stopped.")


def wait(args: argparse.Namespace) -> None:
    _box, state = _open(args.sandbox)
    deadline = time.monotonic() + args.timeout
    while not _listening(state["port"]):
        if time.monotonic() > deadline:
            sys.exit(f"Dashboard did not come up on port {state['port']} in {args.timeout}s")
        time.sleep(0.3)
    print(f"Up: http://localhost:{state['port']}")


def stop(args: argparse.Namespace) -> None:
    box, state = _open(args.sandbox)
    if not _listening(state["port"]):
        print("Not running.")
        return
    (box / "stop").touch()
    deadline = time.monotonic() + 20
    while _listening(state["port"]) or (box / "stop").exists():
        if time.monotonic() > deadline:
            sys.exit(f"Port {state['port']} is still in use, 'serve' did not stop")
        time.sleep(0.3)
    print("Stopped.")


def check(args: argparse.Namespace) -> None:
    _box, state = _open(args.sandbox)
    before = state["production"]
    if before is None:
        sys.exit(f"Production was not recorded: no config in {state['production_root']}")
    after = _snapshot(Path(state["production_root"]))
    if after is None:
        sys.exit("Production config is gone")
    old, new = before["files"], after["files"]
    changed = sorted(p for p in old.keys() | new.keys() if old.get(p) != new.get(p))
    print(f"Compared {len(new)} production files. Dashboard up before/now: {before['dashboard_up']}/{after['dashboard_up']}")
    for path in changed:
        print(f"CHANGED {path}")
    if changed or before["dashboard_up"] != after["dashboard_up"]:
        sys.exit("Production changed since 'create'. Find out whether it was production itself (see SKILL.md)")
    print("Production unchanged.")


def destroy(args: argparse.Namespace) -> None:
    box, state = _open(args.sandbox)
    if _listening(state["port"]):
        sys.exit("Still running, use 'stop' first")
    shutil.rmtree(box)
    print(f"Removed {box}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("create", help="make a new sandbox and record the state of production")
    p.add_argument("--llm", choices=("stub", "real"), default="stub")
    p.add_argument("--model", default="google/gemma-4-e4b", help="LM Studio model for --llm real")
    p.add_argument("--no-review", action="store_true", help="move files directly instead of staging them")
    p.add_argument("--production", help="production checkout (default: the main checkout of this repository)")
    p.set_defaults(func=create)

    for name, func, text in (
        ("run", run, "run one sortai command in the sandbox"),
        ("serve", serve, "run the dashboard and inbox watcher until 'stop' (blocks)"),
        ("wait", wait, "wait until the dashboard answers"),
        ("stop", stop, "stop 'serve'"),
        ("check", check, "compare production with its state at 'create'"),
        ("destroy", destroy, "delete the sandbox"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("sandbox")
        p.set_defaults(func=func)
        if name == "run":
            p.add_argument("args", nargs=argparse.REMAINDER)
        elif name == "serve":
            p.add_argument("--no-watch", action="store_true")
            p.add_argument("--tray", action="store_true", help="run the Windows tray app instead")
        elif name == "wait":
            p.add_argument("--timeout", type=float, default=30)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
