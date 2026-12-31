"""Tests for the private benchmark, above all that nothing private is printed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import fitz
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from sortai import benchmark, benchmark_privacy
from sortai.benchmark_privacy import BenchmarkError, checked_summary, private_output, refuse_claude
from sortai.benchmark_review import Review, create_app
from sortai.cli import main
from sortai.config import Config, LMStudioConfig

REPO = Path(__file__).parents[1]
SECRET = "geheim"  # part of every private string below: content, names, folders, answers, errors


@pytest.fixture(autouse=True)
def results_in_tmp_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def make_pdf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as doc:
        doc.new_page().insert_text((50, 50), text)
        doc.save(path)


@pytest.fixture
def cfg(tmp_path) -> Config:
    archive = tmp_path / f"{SECRET}-archive"
    for folder in ("bank/letters", "bank/statements", "insurance"):
        for i in range(8):
            make_pdf(archive / f"{SECRET}-{folder}" / f"{SECRET}_{i}.pdf", f"{SECRET} {folder} {i}")
    (archive / f"{SECRET}-bank" / "folder-description.md").write_text(f"{SECRET} description")
    (archive / "classification-memory.md").write_text(f"1. {SECRET} rule")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    return Config(
        inbox=inbox, archive=archive, prompts_dir=REPO / "prompts", log_file=tmp_path / "logs" / "log.jsonl",
        lm_studio=LMStudioConfig(model="test/model"), benchmark_dir=tmp_path / "private" / "sortai-benchmark",
    )


class Spoken(list):
    def __call__(self, sentence, *numbers):
        self.append(benchmark_privacy._fill(sentence, numbers))


@pytest.fixture
def say():
    return Spoken()


def add_run(cfg: Config, folders: dict[int, "str | None"] | list, version: int = 1, part: str = "tuning") -> int:
    """Store a run with the given answer per document (or a list of repeats)."""
    runs = cfg.benchmark_dir / "runs"
    runs.mkdir(exist_ok=True)
    number = len(list(runs.iterdir())) + 1
    repeats = [
        {str(i): {"folder": f, "summary": SECRET, "reasons": [SECRET], "stage": None if f else "naming",
                  "kind": None if f else "other", "error": "" if f else SECRET, "seconds": 1.0}
         for i, f in repeat.items()}
        for repeat in (folders if isinstance(folders, list) else [folders])
    ]
    data = {"run": number, "date": "2026-01-01", "set_version": version, "part": part,
            "settings": benchmark._settings(cfg), "repeats": repeats}
    (runs / f"run-{number:03}.json").write_text(json.dumps(data))
    return number


# ---------------------------------------------------------------- end to end

class StubLLM(BaseHTTPRequestHandler):
    """Answers with private text, and fails in every way the pipeline knows."""

    calls = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        props = body["response_format"]["json_schema"]["schema"]["properties"]
        prompt = body["messages"][-1]["content"]
        status, content = 200, None
        if "message" in props:
            content = {"message": "hi"}
        elif "can_classify" in props:
            type(self).calls += 1
            if self.calls % 6 == 1:
                content = {"can_classify": False, "summary": "", "reason": f"{SECRET} refusal"}
            elif self.calls % 6 == 2:
                content = f'{{"summary": "{SECRET} cut off'
            elif self.calls % 6 == 3:
                status, content = 400, f"{SECRET} server error"
            else:
                content = {"can_classify": True, "summary": f"{SECRET} summary", "reason": ""}
        elif "choice" in props:
            options = props["choice"]["enum"]
            if self.calls % 6 == 4:
                options = [f"{SECRET}-invented"]
            content = {"reasoning": f"{SECRET} reasoning", "choice": options[0]}
        else:
            content = {"reasoning": f"{SECRET} reasoning", "filename": f"{SECRET}_name"}
        assert "sortai-benchmark" in prompt or "choice" not in props
        text = content if isinstance(content, str) else json.dumps(content)
        reply = {"error": {"message": text}} if status != 200 else {
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        }
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def write_config(cfg: Config, url: str) -> Path:
    path = cfg.inbox.parent / f"{SECRET}-config.toml"
    path.write_text(
        f'inbox = "{cfg.inbox.as_posix()}"\narchive = "{cfg.archive.as_posix()}"\n'
        f'prompts_dir = "{cfg.prompts_dir.as_posix()}"\n[lm_studio]\nbase_url = "{url}"\nmodel = "test/model"\n'
        f'model_ttl = 300\n[benchmark]\ndir = "{cfg.benchmark_dir.as_posix()}"\n',
        encoding="utf-8",
    )
    return path


def sortai(config: Path, *args: str, claude: bool = False, code: str = "pass") -> subprocess.CompletedProcess:
    """Run the real program in its own process, so that all of its output is seen."""
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    if claude:
        env["CLAUDECODE"] = "1"
    start = f"import sys; from sortai.cli import main; {code}; main(['--config', *sys.argv[1:]])"
    return subprocess.run(
        [sys.executable, "-c", start, str(config), "benchmark", *args],
        cwd=config.parent, env=env, capture_output=True, text=True, timeout=120,
    )


NOISE = (
    "import os, logging, atexit, sortai.benchmark as b; real = b.Pipeline.run\n"
    "def noisy(self, pdf):\n"
    f"    print('{SECRET} print'); logging.warning('{SECRET} log'); os.write(1, b'{SECRET} fd1'); os.write(2, b'{SECRET} fd2')\n"
    f"    os.system('echo {SECRET} child')\n"
    "    return real(self, pdf)\n"
    f"b.Pipeline.run = noisy; atexit.register(lambda: os.write(2, b'{SECRET} at exit'))\n"
)


def sortai_noisy(config: Path, *args: str) -> subprocess.CompletedProcess:
    return sortai(config, *args, claude=True, code=f"exec({NOISE!r})")


def assert_nothing_private(*texts: str) -> None:
    for text in texts:
        assert SECRET not in text.lower()


def test_agent_sees_only_scores(cfg, stub_url):
    config = write_config(cfg, stub_url)
    made = sortai(config, "setup", "-n", "20")
    assert made.returncode == 0, made.stdout
    assert "20 documents, 14 for tuning and 6 held back" in made.stdout

    done = sortai_noisy(config, "run", "--repeat", "2")
    assert done.returncode == 0, done.stdout
    results = config.parent / "benchmark-results"
    summary = json.loads((results / "run-001.json").read_text())
    assert summary["documents"] == 14
    first = summary["repeats"][0]
    # The stub provoked every kind of failure, and each could have quoted private text.
    for kind in ("not_classifiable", "broken_answer", "llm_error", "other"):
        assert first[f"failed_{kind}"] > 0, kind
    assert first["correct"] + first["near"] + first["wrong"] + first["no_result"] == 14

    again = sortai(config, "score", "1", claude=True)
    compared = sortai(config, "compare", "1", "1", claude=True)
    assert again.returncode == compared.returncode == 0
    assert "0 documents better, 0 worse, 14 the same" in compared.stdout
    for process in (made, done, again, compared):
        assert_nothing_private(process.stdout, process.stderr)
    assert made.stderr == again.stderr == compared.stderr == ""
    assert_nothing_private(*(p.read_text() + p.name for p in results.iterdir()))

    # The private texts did exist, they just went to the private folder.
    log = (cfg.benchmark_dir / "private-output.log").read_text(encoding="utf-8")
    for noise in ("print", "log", "fd1", "fd2", "child", "at exit"):
        assert f"{SECRET} {noise}" in log
    assert f"{SECRET} refusal" in (cfg.benchmark_dir / "runs" / "run-001.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("breakage", ["config", "set", "crash", "server"])
def test_errors_print_nothing_private(cfg, say, breakage):
    benchmark.setup(cfg, say, 10)
    config, code = write_config(cfg, "http://127.0.0.1:9"), "pass"
    if breakage == "config":
        config.write_text(f'inbox = "{SECRET}')
    elif breakage == "set":
        (cfg.benchmark_dir / "v1" / "set.json").write_text(f'{{"{SECRET}": ')
    elif breakage == "crash":
        code = f"exec(\"import sortai.benchmark as b\\ndef f(*a): raise OSError('{SECRET}')\\nb._check_llm = f\")"
    result = sortai(config, "run", claude=True, code=code)
    assert result.returncode == 1
    assert "Stopped" in result.stdout
    assert_nothing_private(result.stdout, result.stderr)
    assert "Traceback" not in result.stdout + result.stderr


@pytest.mark.parametrize("command", [["setup"], ["refresh"], ["review"], ["run", "--final"]])
def test_owner_commands_refuse_claude(cfg, say, monkeypatch, command):
    benchmark.setup(cfg, say, 10)
    before = sorted(cfg.benchmark_dir.rglob("*"))
    monkeypatch.setenv("CLAUDECODE", "1")
    result = CliRunner().invoke(main, ["--config", str(write_config(cfg, "http://127.0.0.1:9")), "benchmark", *command])
    assert result.exit_code == 1
    assert "Claude may not" in result.output or "Only the owner" in result.output
    assert_nothing_private(result.output)
    assert [p for p in sorted(cfg.benchmark_dir.rglob("*")) if p.name != "private-output.log"] == before


def test_validate_refuses_claude_on_real_documents(cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDECODE", "1")
    args = ["--config", str(write_config(cfg, "http://127.0.0.1:9")), "validate", "sample", str(tmp_path / "s.json")]
    result = CliRunner().invoke(main, args)
    assert result.exit_code != 0 and not (tmp_path / "s.json").exists()
    assert_nothing_private(result.output)
    (cfg.archive / benchmark_privacy.MADE_UP_MARKER).touch()
    assert CliRunner().invoke(main, args).exit_code == 0


# ------------------------------------------------------------------- privacy

def test_only_numbers_can_be_printed(capsys):
    with private_output(None) as say:
        say("{} of {}", 1, 2.5)
        for private in (SECRET, Path(SECRET), None, [SECRET]):
            with pytest.raises(TypeError):
                say("{}", private)
    assert capsys.readouterr().out == "1 of 2.5\n"
    with pytest.raises(TypeError):
        BenchmarkError("{}", SECRET)


def test_summary_accepts_only_allowed_fields_and_values(cfg, say):
    benchmark.setup(cfg, say, 10)
    summary = benchmark.summarize_run(cfg.benchmark_dir, add_run(cfg, {1: f"{SECRET}-bank", 2: None}))
    assert_nothing_private(json.dumps(summary))
    with pytest.raises(ValueError):
        checked_summary({**summary, "file": SECRET})
    # The model name comes from the config, so its form is limited, not its words.
    for name in summary:
        with pytest.raises(ValueError):
            checked_summary({**summary, name: f"{SECRET} Müller, 12.50 EUR"})
    with pytest.raises(ValueError):
        checked_summary({**summary, "repeats": [{**summary["repeats"][0], "file": SECRET}]})
    with pytest.raises(ValueError):
        checked_summary({**summary, "repeats": [{**summary["repeats"][0], "wrong": SECRET}]})


def test_refuse_claude_allows_made_up_documents(monkeypatch):
    refuse_claude(made_up=False)
    monkeypatch.setenv("CLAUDECODE", "1")
    refuse_claude(made_up=True)
    with pytest.raises(BenchmarkError):
        refuse_claude(made_up=False)


@pytest.mark.parametrize("place", ["archive", "repository", "name"])
def test_setup_refuses_unsafe_places(cfg, say, place, tmp_path):
    if place == "archive":
        cfg.benchmark_dir = cfg.archive / "sortai-benchmark"
    elif place == "repository":
        (tmp_path / "private" / ".git").mkdir(parents=True)
    else:
        cfg.benchmark_dir = tmp_path / "other-name"  # the deny rules would not cover it
    with pytest.raises(BenchmarkError):
        benchmark.setup(cfg, say, 10)


# ----------------------------------------------------------------------- set

def test_setup_covers_main_folders_and_hides_the_answer(cfg, say):
    twin = cfg.archive / "other" / "twin.pdf"
    twin.parent.mkdir()
    original = cfg.archive / f"{SECRET}-insurance" / f"{SECRET}_0.pdf"
    twin.write_bytes(original.read_bytes())
    (cfg.archive / "unfiled.pdf").write_bytes(b"x")
    benchmark.setup(cfg, say, 25)
    current = benchmark.BenchmarkSet(cfg.benchmark_dir)
    assert len(current.documents) == 24  # 25 files, two of them the same document
    assert len({d["sha256"] for d in current.documents}) == 24
    both = [d for d in current.documents if len(d["accepted"]) == 2]
    assert [d["accepted"] for d in both] == [[f"{SECRET}-insurance", "other"]]
    # No chosen document is left in the snapshot, neither by name nor by content.
    left = {p.relative_to(current.archive).as_posix() for p in current.archive.rglob("*") if p.is_file()}
    assert left == {"unfiled.pdf", "classification-memory.md", f"{SECRET}-bank/folder-description.md"}
    assert (current.archive / "other").is_dir()
    for d in current.documents:
        assert benchmark._sha256(current.pdf(d)) == d["sha256"]


def test_snapshot_keeps_other_files(cfg, say):
    benchmark.setup(cfg, say, 10)
    current = benchmark.BenchmarkSet(cfg.benchmark_dir)
    others = list(current.archive.rglob("*.pdf"))
    assert len(others) == 14 and all(p.stat().st_size for p in others)
    benchmark.refresh(cfg, say, names_only=True)
    current = benchmark.BenchmarkSet(cfg.benchmark_dir)
    others = list(current.archive.rglob("*.pdf"))
    assert len(others) == 14 and not any(p.stat().st_size for p in others)
    assert (current.archive / "classification-memory.md").read_text() == f"1. {SECRET} rule"


def test_setup_checks_disk_space_and_existing_set(cfg, say, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(benchmark.shutil, "disk_usage", lambda _: type("U", (), {"free": 10})())
        with pytest.raises(BenchmarkError, match="names-only"):
            benchmark.setup(cfg, say, 10)
    benchmark.setup(cfg, say, 10)
    with pytest.raises(BenchmarkError, match="already"):
        benchmark.setup(cfg, say, 10)


def test_shares_cover_every_folder_then_follow_size():
    assert benchmark._shares({"a": 90, "b": 9, "c": 1}, 20) == {"a": 17, "b": 2, "c": 1}
    assert benchmark._shares({"a": 2, "b": 1}, 100) == {"a": 2, "b": 1}
    assert sum(benchmark._shares({"a": 5, "b": 5, "c": 5}, 2).values()) == 2


def test_live_archive_changes_do_not_affect_the_set(cfg, say):
    benchmark.setup(cfg, say, 10)
    number = add_run(cfg, {1: benchmark.BenchmarkSet(cfg.benchmark_dir).documents[0]["accepted"][0]})
    before = benchmark.summarize_run(cfg.benchmark_dir, number)
    cfg.archive.rename(cfg.archive.with_name("moved"))
    assert benchmark.summarize_run(cfg.benchmark_dir, number) == before
    assert before["repeats"][0]["correct"] == 1


def test_refresh_follows_a_reorganization(cfg, say):
    benchmark.setup(cfg, say, 24)
    current = benchmark.BenchmarkSet(cfg.benchmark_dir)
    bank, letters, insurance = f"{SECRET}-bank", f"{SECRET}-bank/letters", f"{SECRET}-insurance"
    letter = next(d for d in current.documents if d["accepted"] == [letters])
    letter["accepted"].append(f"{bank}/statements")
    wrong_place, gone = [d for d in current.documents if d["accepted"] == [insurance]][:2]
    wrong_place["accepted"], wrong_place["rejected"] = [letters], [bank]
    current.save()
    # Move both bank folders one level up, and delete one document.
    for name in ("letters", "statements"):
        (cfg.archive / bank / name).rename(cfg.archive / name)
    live = next(p for p in cfg.archive.rglob("*.pdf") if benchmark._sha256(p) == gone["sha256"])
    live.unlink()

    benchmark.refresh(cfg, say)
    new = {d["id"]: d for d in benchmark.BenchmarkSet(cfg.benchmark_dir).documents}
    assert benchmark.BenchmarkSet(cfg.benchmark_dir).version == 2
    assert gone["id"] not in new and len(new) == 23
    assert new[letter["id"]]["accepted"] == ["letters", "statements"]
    assert new[wrong_place["id"]]["accepted"] == ["letters"]
    assert new[wrong_place["id"]]["rejected"] == [bank]
    assert {d["part"] for d in new.values()} == {"tuning", "final"}
    assert all(new[d["id"]]["part"] == d["part"] for d in current.documents if d["id"] in new)
    assert "16 documents are filed elsewhere than before." in say
    # Version 1 is still there for its runs.
    assert benchmark.BenchmarkSet(cfg.benchmark_dir, 1).documents == current.documents


def test_moved_is_none_when_uncertain(tmp_path):
    (tmp_path / "x" / "b").mkdir(parents=True)
    (tmp_path / "y" / "b").mkdir(parents=True)
    assert benchmark._moved("a/b", {("a", "x")}, tmp_path) == "x/b"
    assert benchmark._moved("a/b", {("a", "x"), ("a", "y")}, tmp_path) is None
    assert benchmark._moved("a/c", {("a", "x")}, tmp_path) is None
    assert benchmark._moved("b", {("", "x")}, tmp_path) == "x/b"
    assert benchmark._moved("x", set(), tmp_path) == "x"


# ------------------------------------------------------------------- scoring

@pytest.mark.parametrize("folder, expected", [
    ("a/b", "correct"), ("a", "near"), ("a/b/c", "near"), ("a/bc", "wrong"), (".", "wrong"), (None, "no_result"),
])
def test_outcome(folder, expected):
    assert benchmark.outcome(folder, ["a/b"]) == expected


def test_repeats_and_compare(cfg, say):
    benchmark.setup(cfg, say, 20)
    right = {d["id"]: d["accepted"][0] for d in benchmark.BenchmarkSet(cfg.benchmark_dir).documents if d["part"] == "tuning"}
    ids = list(right)
    first = add_run(cfg, [dict.fromkeys(ids, "nowhere"), {**dict.fromkeys(ids, "nowhere"), ids[0]: right[ids[0]]}])
    second = add_run(cfg, {**right, ids[0]: "nowhere"})
    summary = benchmark.summarize_run(cfg.benchmark_dir, first)
    assert summary["changed_between_repeats"] == 1
    assert summary["disagreements_not_reviewed"] == 14
    benchmark.compare(cfg, say, first, second)
    assert "From run 1 to run 2: 13 documents better, 1 worse, 0 the same." in say
    assert "So chance is an unlikely explanation." in say
    with pytest.raises(BenchmarkError):
        benchmark.compare(cfg, say, first, add_run(cfg, right, part="final"))
    with pytest.raises(BenchmarkError):
        benchmark.compare(cfg, say, first, 99)


# -------------------------------------------------------------------- review

@pytest.fixture
def review_page(cfg, say):
    benchmark.setup(cfg, say, 10)
    document = benchmark.BenchmarkSet(cfg.benchmark_dir).documents[0]
    add_run(cfg, [{1: "x"}, {1: "y"}])
    stopped = []
    app = create_app(Review(cfg.benchmark_dir), "token", 5000, lambda: stopped.append(True))
    client = TestClient(app, base_url="http://127.0.0.1:5000")
    return client, document["accepted"][0], stopped


def saved(cfg) -> dict:
    return benchmark.BenchmarkSet(cfg.benchmark_dir).documents[0]


def test_review_verdicts(cfg, review_page):
    client, home, stopped = review_page
    items = client.get("/token/items").json()["items"]
    assert [i["folder"] for i in items] == ["x", "y"]
    judge = lambda folder, verdict: client.post(  # noqa: E731
        "/token/verdict", json={"document": 1, "folder": folder, "verdict": verdict})
    assert len(judge("x", "also_correct").json()["items"]) == 1
    assert saved(cfg)["accepted"] == [home, "x"]
    assert len(client.post("/token/undo").json()["items"]) == 2
    assert saved(cfg)["accepted"] == [home]
    judge("x", "wrong")
    assert saved(cfg)["rejected"] == ["x"]
    assert judge("y", "only_correct").json()["items"] == []
    assert saved(cfg)["accepted"] == ["y"] and home in saved(cfg)["rejected"]
    assert judge("invented", "also_correct").status_code == 404
    client.post("/token/done")
    assert stopped


def test_review_page_is_protected(review_page):
    client, _home, _stopped = review_page
    response = client.get("/token/pdf/1")
    assert response.content.startswith(b"%PDF") and response.headers["cache-control"] == "no-store"
    assert client.get("/token/").status_code == 200
    for path in ("/", "/items", "/wrong/items", "/wrong/pdf/1", "/docs", "/openapi.json", "/token/pdf/999"):
        assert client.get(path).status_code == 404
    assert client.get("/token/items", headers={"host": "evil.example"}).status_code == 404


def test_claude_deny_rules_cover_the_folder():
    deny = json.loads((REPO / ".claude" / "settings.json").read_text())["permissions"]["deny"]
    for tool in ("Read", "Edit"):
        assert f"{tool}(//**/{benchmark.FOLDER_NAME}/**)" in deny
    for shell in ("Bash", "PowerShell"):
        assert f"{shell}(*{benchmark.FOLDER_NAME}*)" in deny
