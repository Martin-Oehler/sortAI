"""Two-stage LLM pipeline: summarize → explore the archive and file."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import TypedDict

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

from sortai.agent import AgentError, FilingAgent
from sortai.config import Config
from sortai.llm_client import LLMResponse, LMStudioClient
from sortai.pdf_reader import extract_text, render_pages
from sortai.prompts import load_prompt, render
from sortai.vault_tools import Vault


class ClassificationError(Exception):
    """Raised when the document cannot be classified, or the model reaches no decision."""


class StageInteraction(TypedDict):
    stage: str
    step: int
    prompt: str
    answer: str
    reasoning: str

# Max characters of document text forwarded to the LLM per call.
_MAX_TEXT_CHARS = 4000

_VISION_PLACEHOLDER = "(See attached PDF page images.)"


def _truncate(text: str) -> str:
    if len(text) <= _MAX_TEXT_CHARS:
        return text
    return text[:_MAX_TEXT_CHARS] + "\n…[truncated]"


def _document_value(text: str, images: list[str] | None) -> str:
    """The value substituted for {{document_text}}: vision placeholder or (truncated) text."""
    if images:
        return _VISION_PLACEHOLDER
    return _truncate(text)


def _log_exchange(console: Console, stage: str, prompt: str, response: str, reasoning: str = "") -> None:
    """Pretty-print a prompt/response exchange (verbose mode)."""
    console.print(Rule(f"[bold cyan]{stage}[/bold cyan]"))
    console.print(Panel(Markdown(prompt), title="[dim]prompt[/dim]", border_style="dim"))
    if reasoning:
        console.print(Panel(reasoning.strip(), title="[dim]reasoning[/dim]", border_style="yellow"))
    console.print(Panel(response.strip(), title="[dim]response[/dim]", border_style="green"))


_CHAR_MAP = {
    'ä': 'ae', 'ö': 'oe', 'ü': 'ue', 'ß': 'ss',
    'æ': 'ae', 'ø': 'oe', 'å': 'aa',
}


def _sanitize_filename(raw: str) -> str:
    """Transliterate common non-ASCII chars, then keep only lowercase alphanum/hyphen/underscore."""
    name = raw.strip().lower()
    for char, replacement in _CHAR_MAP.items():
        name = name.replace(char, replacement)
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode('ascii')
    name = re.sub(r"[^a-z0-9_\-]", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        name = "document"
    if not name.endswith(".pdf"):
        name += ".pdf"
    return name


class Pipeline:
    def __init__(self, config: Config, client: LMStudioClient, verbose: bool = False) -> None:
        self.config = config
        self.client = client
        self.verbose = verbose
        self._console = Console()

    def _log_exchange(self, stage: str, prompt: str, response: str, reasoning: str = "") -> None:
        _log_exchange(self._console, stage, prompt, response, reasoning)

    def summarize(self, text: str, user_hint: str | None = None, images: list[str] | None = None) -> tuple[str, list[StageInteraction]]:
        """Stage 1 — summarize the document text.

        Raises ClassificationError if the model determines the content is unclassifiable.
        """
        template = load_prompt(self.config.prompts_dir, "summarize")
        prompt = render(
            template,
            document_text=_document_value(text, images),
            user_hint=user_hint or None,
        )
        schema = {
            "type": "object",
            "properties": {
                "can_classify": {"type": "boolean"},
                "summary": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["can_classify", "summary", "reason"],
            "additionalProperties": False,
        }
        resp = self.client.complete_structured(prompt, schema, images=images)
        parsed = json.loads(resp.content)
        interactions = [StageInteraction(stage="summarize", step=1,
            prompt=prompt, answer=parsed.get("summary", ""), reasoning=parsed.get("reason", ""))]
        if self.verbose:
            if parsed["can_classify"]:
                self._log_exchange("Stage 1 — Summarize", prompt, parsed["summary"],
                    reasoning=parsed.get("reason", ""))
            else:
                self._log_exchange("Stage 1 — Summarize", prompt,
                    f"[CANNOT CLASSIFY] {parsed.get('reason', '')}")
        if not parsed["can_classify"]:
            raise ClassificationError(parsed.get("reason") or "model refused to classify")
        return parsed["summary"].strip(), interactions

    def explore_and_file(
        self,
        text: str,
        summary: str,
        user_hint: str | None = None,
        images: list[str] | None = None,
        source: Path | None = None,
    ) -> tuple[Path, str, list[StageInteraction]]:
        """Stage 2 — let the model explore the archive and pick folder and filename.

        *source* is the document itself. It is hidden from the model if it already
        lies in the archive, as it does during validation. Raises ClassificationError
        if the model does not come to a decision.
        """
        cfg = self.config
        vault = Vault(
            cfg.archive,
            description_filename=cfg.folder_description_filename,
            subfolder_preview_count=cfg.subfolder_preview_count,
            hidden=(source,) if source else (),
        )
        memory = None
        if cfg.enable_memory:
            from sortai.memory import load_memory_text  # local import avoids cycle
            memory = (load_memory_text(cfg.memory_path) or "").strip()
        prompt = render(
            load_prompt(cfg.prompts_dir, "agent"),
            folder_listing=vault.overview(),
            similar=vault.similar(text or summary) or "(none)",
            summary=summary,
            document_text=_document_value(text, images),
            memory=f"Rules learned from earlier corrections (apply them when relevant):\n\n{memory}" if memory else None,
            user_hint=user_hint or None,
        )
        try:
            result = FilingAgent(self.client, vault, cfg.max_agent_turns).run(prompt, images)
        except AgentError as exc:
            raise ClassificationError(str(exc)) from exc
        interactions = [
            StageInteraction(stage="explore", step=i, prompt=s.seen, answer=s.action, reasoning=s.reasoning)
            for i, s in enumerate(result.steps, 1)
        ]
        if self.verbose:
            for ix in interactions:
                self._log_exchange(f"Stage 2 — Explore (step {ix['step']})", ix["prompt"], ix["answer"],
                    reasoning=ix["reasoning"])
        filename = _sanitize_filename(re.sub(r"\.pdf$", "", result.filename.strip(), flags=re.IGNORECASE))
        return result.folder, filename, interactions

    def run(self, pdf_path: Path, user_hint: str | None = None) -> tuple[Path, str, str, list[StageInteraction]]:
        """Run both stages and return (target_folder, filename, summary, interactions)."""
        if self.config.lm_studio.use_vision:
            images = render_pages(pdf_path, self.config.lm_studio.vision_max_pages)
            text = ""
        else:
            images = None
            text = extract_text(pdf_path)
        summary, s1 = self.summarize(text, user_hint, images=images)
        target_folder, filename, s2 = self.explore_and_file(text, summary, user_hint, images, source=pdf_path)
        return target_folder, filename, summary, s1 + s2
