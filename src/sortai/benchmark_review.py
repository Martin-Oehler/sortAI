"""Local page on which the owner judges answers that differ from the archive.

It shows document content, so an agent may not start it, and the address contains
a secret that is only given to the browser and never printed.
"""

from __future__ import annotations

import secrets
import socket
import webbrowser
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from sortai.benchmark import BenchmarkSet, _by_id, _load_run, _numbered, benchmark_dir, open_disagreements
from sortai.benchmark_privacy import BenchmarkError, Say, refuse_claude
from sortai.config import Config

_PAGE = Path(__file__).parent / "static" / "benchmark_review.html"
_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}
# Not on the PDFs, where it can stop the browser's own viewer.
_PAGE_POLICY = (
    "default-src 'none'; connect-src 'self'; frame-src 'self'; "
    "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'"
)


class Verdict(BaseModel):
    document: int
    folder: str
    # also_correct: both folders are fine. only_correct: the archive is wrong.
    verdict: Literal["wrong", "also_correct", "only_correct"]


class Review:
    """The open disagreements of all runs with the newest version of the set."""

    def __init__(self, folder: Path) -> None:
        self.set = BenchmarkSet(folder)
        self.runs = [
            data for n in sorted(_numbered(folder / "runs", r"run-(\d+)\.json"))
            if (data := _load_run(folder, n))["set_version"] == self.set.version
        ]
        self.undo_state: tuple[dict, list, list] | None = None
        self.judged = 0

    def open_items(self) -> list[dict]:
        documents, items = _by_id(self.set), {}
        for data in self.runs:
            for (i, folder), answer in open_disagreements(data, documents).items():
                items.setdefault((int(i), folder), {
                    "document": int(i), "folder": folder, "accepted": documents[i]["accepted"],
                    "summary": answer["summary"], "reasons": answer["reasons"],
                })
        return [items[key] for key in sorted(items)]

    def judge(self, verdict: Verdict) -> None:
        document = _by_id(self.set).get(str(verdict.document))
        if document is None or not any(
            (item["document"], item["folder"]) == (verdict.document, verdict.folder) for item in self.open_items()
        ):
            raise HTTPException(status_code=404)
        self.undo_state = document, list(document["accepted"]), list(document["rejected"])
        if verdict.verdict == "wrong":
            document["rejected"].append(verdict.folder)
        elif verdict.verdict == "also_correct":
            document["accepted"].append(verdict.folder)
        else:
            document["rejected"] += document["accepted"]
            document["accepted"] = [verdict.folder]
        self.judged += 1
        self.set.save()

    def undo(self) -> None:
        if self.undo_state:
            document, document["accepted"], document["rejected"] = self.undo_state
            self.undo_state = None
            self.judged -= 1
            self.set.save()


def create_app(state: Review, token: str, port: int, stop) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    base = f"/{token}"

    @app.middleware("http")
    async def protect(request: Request, call_next):
        # The host check stops other websites from reaching this server by a DNS trick.
        if request.headers.get("host") != f"127.0.0.1:{port}":
            return HTMLResponse(status_code=404)
        response = await call_next(request)
        response.headers.update(_HEADERS)
        return response

    def listing() -> dict:
        return {"items": state.open_items(), "can_undo": state.undo_state is not None}

    @app.get(base + "/")
    def page() -> HTMLResponse:
        return HTMLResponse(
            _PAGE.read_text(encoding="utf-8"), headers={"Content-Security-Policy": _PAGE_POLICY}
        )

    @app.get(base + "/items")
    def items() -> dict:
        return listing()

    @app.get(base + "/pdf/{number}")
    def pdf(number: int) -> FileResponse:
        document = _by_id(state.set).get(str(number))
        if document is None:
            raise HTTPException(status_code=404)
        return FileResponse(state.set.pdf(document), media_type="application/pdf")

    @app.post(base + "/verdict")
    def verdict(body: Verdict) -> dict:
        state.judge(body)
        return listing()

    @app.post(base + "/undo")
    def undo() -> dict:
        state.undo()
        return listing()

    @app.post(base + "/done")
    def done() -> dict:
        stop()
        return {}

    return app


def review(cfg: Config, say: Say) -> None:
    state = Review(benchmark_dir(cfg))
    refuse_claude(state.set.data["made_up"])
    if not state.open_items():
        say("Nothing to judge: every answer so far matches an accepted folder or has a verdict.")
        return
    with socket.create_server(("127.0.0.1", 0)) as sock:
        port, token = sock.getsockname()[1], secrets.token_urlsafe(32)
        server: uvicorn.Server | None = None

        def stop() -> None:
            server.should_exit = True

        app = create_app(state, token, port, stop)
        server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False))
        # The socket listens already, so the browser waits until the server is up.
        if not webbrowser.open(f"http://127.0.0.1:{port}/{token}/"):
            raise BenchmarkError("The browser could not be opened.")
        say("The review page is open in your browser. {} answers to judge. Press 'Done' there to finish.",
            len(state.open_items()))
        server.run(sockets=[sock])
    say("{} answers judged, {} left.", state.judged, len(state.open_items()))
    say("'sortai benchmark score' with a run's number shows its scores with these verdicts.")
