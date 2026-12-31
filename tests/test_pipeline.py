"""Comprehensive unit tests for sortai.pipeline.Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sortai.config import Config, LMStudioConfig
from sortai.llm_client import ChatTurn, LLMResponse, ToolCall
from sortai.pipeline import ClassificationError, Pipeline, _sanitize_filename


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def load_prompt(monkeypatch):
    """Patch the module-level prompt loader so tests supply templates in-memory.

    Prompt loading moved off the client (item 12); the pipeline now calls the
    module-level ``load_prompt(prompts_dir, name)``. Rendering is left un-patched
    so tests exercise the real single-pass ``render``.
    """
    mock = MagicMock(return_value="")
    monkeypatch.setattr("sortai.pipeline.load_prompt", mock)
    return mock


def make_config(archive: Path) -> Config:
    """Return a minimal Config whose archive points to *archive*."""
    cfg = Config.__new__(Config)
    cfg.inbox = archive
    cfg.archive = archive
    cfg.prompts_dir = Path("prompts")
    cfg.log_file = Path("logs/sortai.jsonl")
    cfg.dry_run = False
    cfg.max_agent_turns = 15
    cfg.lm_studio = LMStudioConfig()
    cfg.folder_description_filename = "folder-description.md"
    cfg.subfolder_preview_count = 5
    return cfg


def _r(content: str, reasoning: str = "") -> LLMResponse:
    """Shorthand to create an LLMResponse with plain content."""
    return LLMResponse(content=content, reasoning=reasoning)


def _rj(data: dict) -> LLMResponse:
    """Shorthand to create an LLMResponse with JSON content (structured output)."""
    return LLMResponse(content=json.dumps(data), reasoning="")


def _summarize_resp(summary: str = "summary", reason: str = "", can_classify: bool = True) -> LLMResponse:
    return _rj({"can_classify": can_classify, "summary": summary, "reason": reason})


# ---------------------------------------------------------------------------
# _sanitize_filename
# ---------------------------------------------------------------------------

class TestSanitizeFilename:
    def test_plain_string_gets_pdf_extension(self):
        assert _sanitize_filename("invoice") == "invoice.pdf"

    def test_already_has_pdf_extension(self):
        # Dots are replaced by underscores, so "invoice.pdf" → "invoice_pdf" → "invoice_pdf.pdf"
        result = _sanitize_filename("invoice.pdf")
        assert result == "invoice_pdf.pdf"

    def test_uppercase_is_lowercased(self):
        assert _sanitize_filename("Invoice") == "invoice.pdf"

    def test_spaces_replaced_with_underscore(self):
        assert _sanitize_filename("my document") == "my_document.pdf"

    def test_illegal_chars_replaced(self):
        result = _sanitize_filename("hello/world:foo")
        assert "/" not in result
        assert ":" not in result
        assert result.endswith(".pdf")

    def test_leading_trailing_whitespace_stripped(self):
        assert _sanitize_filename("  invoice  ") == "invoice.pdf"

    def test_empty_string_returns_document_pdf(self):
        assert _sanitize_filename("") == "document.pdf"

    def test_only_illegal_chars_returns_document_pdf(self):
        # After substitution every char becomes "_"; strip("_") → ""; fallback "document"
        assert _sanitize_filename("!!!") == "document.pdf"

    def test_multiple_underscores_collapsed(self):
        result = _sanitize_filename("a   b")
        # Three spaces → three underscores → collapsed to one
        assert result == "a_b.pdf"

    def test_newline_replaced_by_underscore(self):
        # Structured output gives a single stem; newline is just another illegal char.
        result = _sanitize_filename("first_line\nsecond_line")
        assert result == "first_line_second_line.pdf"

    def test_dot_in_name_replaced(self):
        # Dots are not in the allowed set [a-z0-9_-], so they become underscores.
        # "my.file.pdf" → "my_file_pdf" → append .pdf → "my_file_pdf.pdf"
        result = _sanitize_filename("my.file.pdf")
        assert result == "my_file_pdf.pdf"

    def test_german_umlauts_transliterated(self):
        assert _sanitize_filename("für_märz") == "fuer_maerz.pdf"

    def test_sharp_s_transliterated(self):
        assert _sanitize_filename("straße") == "strasse.pdf"

    def test_accented_chars_decomposed(self):
        assert _sanitize_filename("café") == "cafe.pdf"


# ---------------------------------------------------------------------------
# Pipeline.summarize
# ---------------------------------------------------------------------------

class TestSummarize:
    def test_uses_summarize_template(self, tmp_path: Path, load_prompt):
        client = MagicMock()
        load_prompt.side_effect = lambda prompts_dir, name: f"TMPL:{name}:{{{{document_text}}}}"
        client.complete_structured.return_value = _summarize_resp("summary text")
        pipeline = Pipeline(make_config(tmp_path), client)

        result, interactions = pipeline.summarize("hello doc")

        load_prompt.assert_called_once_with(Path("prompts"), "summarize")
        assert client.complete_structured.call_args[0][0] == "TMPL:summarize:hello doc"
        assert result == "summary text"

    def test_text_substituted_into_template(self, tmp_path: Path, load_prompt):
        client = MagicMock()
        load_prompt.return_value = "Please summarize: {{document_text}}"
        client.complete_structured.return_value = _summarize_resp("the summary")
        pipeline = Pipeline(make_config(tmp_path), client)

        pipeline.summarize("my important text")

        assert client.complete_structured.call_args[0][0] == "Please summarize: my important text"

    def test_long_text_is_truncated(self, tmp_path: Path, load_prompt):
        client = MagicMock()
        load_prompt.return_value = "{{document_text}}"
        client.complete_structured.return_value = _summarize_resp("ok")
        pipeline = Pipeline(make_config(tmp_path), client)

        long_text = "x" * 5000
        pipeline.summarize(long_text)

        sent = client.complete_structured.call_args[0][0]
        assert len(sent) < 5000
        assert "truncated" in sent

    def test_returns_stripped_completion(self, tmp_path: Path, load_prompt):
        client = MagicMock()
        load_prompt.return_value = "{{document_text}}"
        client.complete_structured.return_value = _summarize_resp("\n  result with spaces \n")
        pipeline = Pipeline(make_config(tmp_path), client)

        result, _ = pipeline.summarize("text")
        assert result == "result with spaces"

    def test_returns_interaction_with_correct_fields(self, tmp_path: Path, load_prompt):
        client = MagicMock()
        load_prompt.return_value = "Summarize: {{document_text}}"
        client.complete_structured.return_value = _summarize_resp("my summary", reason="thought process")
        pipeline = Pipeline(make_config(tmp_path), client)

        _, interactions = pipeline.summarize("doc text")

        assert len(interactions) == 1
        ix = interactions[0]
        assert ix["stage"] == "summarize"
        assert ix["step"] == 1
        assert ix["answer"] == "my summary"
        assert ix["reasoning"] == "thought process"
        assert "doc text" in ix["prompt"]

    def test_interaction_reasoning_empty_when_absent(self, tmp_path: Path, load_prompt):
        client = MagicMock()
        load_prompt.return_value = "{{document_text}}"
        client.complete_structured.return_value = _summarize_resp("summary", reason="")
        pipeline = Pipeline(make_config(tmp_path), client)

        _, interactions = pipeline.summarize("text")
        assert interactions[0]["reasoning"] == ""

    def test_user_hint_line_dropped_when_absent(self, tmp_path: Path, load_prompt):
        """The {{user_hint}} line is stripped when no hint is supplied."""
        client = MagicMock()
        load_prompt.return_value = "DOC: {{document_text}}\nHINT: {{user_hint}}\nEND"
        client.complete_structured.return_value = _summarize_resp("ok")
        pipeline = Pipeline(make_config(tmp_path), client)

        pipeline.summarize("text")

        sent = client.complete_structured.call_args[0][0]
        assert "HINT:" not in sent
        assert sent == "DOC: text\nEND"

    def test_document_text_containing_placeholder_not_corrupted(self, tmp_path: Path, load_prompt):
        """A document literally containing {{user_hint}} must not corrupt the prompt."""
        client = MagicMock()
        load_prompt.return_value = "DOC: {{document_text}}\nHINT: {{user_hint}}"
        client.complete_structured.return_value = _summarize_resp("ok")
        pipeline = Pipeline(make_config(tmp_path), client)

        pipeline.summarize("evil {{user_hint}} text", user_hint="real hint")

        sent = client.complete_structured.call_args[0][0]
        # The literal placeholder from the document survives verbatim; the real
        # hint is substituted only into the template's own {{user_hint}} slot.
        assert sent == "DOC: evil {{user_hint}} text\nHINT: real hint"


# ---------------------------------------------------------------------------
# Pipeline.explore_and_file and run
# ---------------------------------------------------------------------------

TEMPLATE = "{{memory}}\nDOC {{document_text}}\nSUM {{summary}}\n{{folder_listing}}\nHINT {{user_hint}}"


def _file_turn(folder: str, filename: str = "name") -> ChatTurn:
    args = {"analysis": "fits", "folder": folder, "filename": filename}
    return ChatTurn("", [ToolCall("c1", "file_document", args)])


def _client(*turns: ChatTurn) -> MagicMock:
    client = MagicMock(max_tokens=2048, context_length=None)
    client.loaded_context_length.return_value = 8192
    client.complete_structured.return_value = _summarize_resp("THE SUMMARY")
    client.chat.side_effect = list(turns)
    return client


def _run(cfg: Config, client: MagicMock, pdf: Path, hint: str | None = None):
    with patch("sortai.pipeline.extract_text", return_value="extracted text"):
        return Pipeline(cfg, client).run(pdf, user_hint=hint)


class TestRun:
    @pytest.fixture(autouse=True)
    def template(self, load_prompt):
        load_prompt.return_value = TEMPLATE

    def test_returns_folder_filename_summary_and_interactions(self, tmp_path: Path):
        (tmp_path / "bank").mkdir()
        client = _client(_file_turn("bank", "2024_Brief.pdf"), _file_turn("bank", "2024_Brief.pdf"))

        target, name, summary, interactions = _run(make_config(tmp_path), client, tmp_path / "x.pdf")

        assert (target, name, summary) == (tmp_path / "bank", "2024_brief.pdf", "THE SUMMARY")
        assert [ix["stage"] for ix in interactions] == ["summarize", "explore", "explore"]
        assert interactions[1]["answer"] == "file_document(folder='bank', filename='2024_Brief.pdf')"
        assert interactions[1]["reasoning"] == "fits"

    def test_first_message_holds_document_summary_listing_hint_and_memory(self, tmp_path: Path):
        (tmp_path / "bank").mkdir()
        (tmp_path / "classification-memory.md").write_text("1. RULE", encoding="utf-8")
        client = _client(_file_turn("bank"), _file_turn("bank"))

        _, _, _, interactions = _run(make_config(tmp_path), client, tmp_path / "x.pdf", hint="MY HINT")

        prompt = interactions[1]["prompt"]
        for part in ("extracted text", "THE SUMMARY", "- bank/", "HINT MY HINT", "1. RULE"):
            assert part in prompt
        assert "classification-memory.md" not in prompt

    def test_document_inside_the_archive_is_hidden_from_the_model(self, tmp_path: Path):
        (tmp_path / "answer.pdf").write_bytes(b"%PDF")
        (tmp_path / "other.pdf").write_bytes(b"%PDF")
        look = ChatTurn("", [ToolCall("c0", "list_folder", {"analysis": "", "path": "."})])
        client = _client(look, _file_turn("."), _file_turn("."))

        _, _, _, interactions = _run(make_config(tmp_path), client, tmp_path / "answer.pdf")

        assert "other.pdf" in interactions[2]["prompt"]
        assert "answer.pdf" not in interactions[2]["prompt"]

    def test_no_decision_is_a_classification_error(self, tmp_path: Path):
        client = _client(*[ChatTurn("no idea", [])] * 30)
        with pytest.raises(ClassificationError):
            _run(make_config(tmp_path), client, tmp_path / "x.pdf")
