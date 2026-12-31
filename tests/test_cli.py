"""Tests for sortai CLI commands: extract, tree, and ping."""
from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from sortai.cli import main
from sortai.llm_client import LLMResponse

PROJECT_ROOT = Path(__file__).parent.parent
TEST_INBOX = PROJECT_ROOT / "tests" / "fixtures" / "inbox"
REAL_PDF = TEST_INBOX / "bank_statement.pdf"


@pytest.fixture()
def archive(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    for name in ("bank", "invoices"):
        (root / name).mkdir(parents=True)
    return root


@pytest.fixture()
def config_file(tmp_path: Path, archive: Path) -> Path:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        textwrap.dedent(f"""\
            inbox  = {TEST_INBOX.as_posix()!r}
            archive = {archive.as_posix()!r}
            dry_run = true

            [lm_studio]
            model = "test-model"
        """),
        encoding="utf-8",
    )
    return cfg


@pytest.fixture()
def config_file_with_ttl(tmp_path: Path, archive: Path) -> Path:
    cfg = tmp_path / "config_ttl.toml"
    cfg.write_text(
        textwrap.dedent(f"""\
            inbox  = {TEST_INBOX.as_posix()!r}
            archive = {archive.as_posix()!r}
            dry_run = true

            [lm_studio]
            model = "test-model"
            model_ttl = 300
        """),
        encoding="utf-8",
    )
    return cfg


class TestExtractCommand:
    def test_exits_zero(self, config_file: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["--config", str(config_file), "extract", str(REAL_PDF)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    def test_output_contains_account_statement(self, config_file: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["--config", str(config_file), "extract", str(REAL_PDF)],
            catch_exceptions=False,
        )
        assert "Account Statement" in result.output

    def test_output_does_not_contain_archive_listing(self, config_file: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["--config", str(config_file), "extract", str(REAL_PDF)],
            catch_exceptions=False,
        )
        assert "Banken" not in result.output
        assert "Gesundheit" not in result.output

    def test_max_chars_flag_limits_output(self, config_file: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["--config", str(config_file), "extract", str(REAL_PDF), "-n", "10"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "omitted" in result.output


class TestTreeCommand:
    def test_exits_zero(self, config_file: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["--config", str(config_file), "tree"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    def test_output_contains_bank(self, config_file: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["--config", str(config_file), "tree"],
            catch_exceptions=False,
        )
        assert "bank" in result.output

    def test_output_contains_invoices(self, config_file: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["--config", str(config_file), "tree"],
            catch_exceptions=False,
        )
        assert "invoices" in result.output


class TestPingCommand:
    def test_ping_exits_zero(self, config_file: Path) -> None:
        mock_client = MagicMock()
        mock_client.complete_structured.return_value = LLMResponse(
            content='{"message": "Hello from LM Studio!"}', reasoning=""
        )

        with patch("sortai.llm_client.LMStudioClient.from_config", return_value=mock_client):
            runner = CliRunner()
            result = runner.invoke(
                main,
                ["--config", str(config_file), "ping"],
                catch_exceptions=False,
            )

        assert result.exit_code == 0, result.output

    def test_ping_prints_response(self, config_file: Path) -> None:
        mock_client = MagicMock()
        mock_client.complete_structured.return_value = LLMResponse(
            content='{"message": "Hello from LM Studio!"}', reasoning=""
        )

        with patch("sortai.llm_client.LMStudioClient.from_config", return_value=mock_client):
            runner = CliRunner()
            result = runner.invoke(
                main,
                ["--config", str(config_file), "ping"],
                catch_exceptions=False,
            )

        assert "Hello from LM Studio!" in result.output

    def test_ping_calls_complete_structured_with_hello_prompt(self, config_file: Path) -> None:
        mock_client = MagicMock()
        mock_client.complete_structured.return_value = LLMResponse(
            content='{"message": "Hi!"}', reasoning=""
        )

        with patch("sortai.llm_client.LMStudioClient.from_config", return_value=mock_client):
            runner = CliRunner()
            runner.invoke(
                main,
                ["--config", str(config_file), "ping"],
                catch_exceptions=False,
            )

        mock_client.complete_structured.assert_called_once()
        call_args = mock_client.complete_structured.call_args[0]
        assert "greeting" in call_args[0].lower() or "hello" in call_args[0].lower()

    def test_ping_calls_load_model_when_no_ttl(self, config_file: Path) -> None:
        mock_client = MagicMock()
        mock_client.complete_structured.return_value = LLMResponse(
            content='{"message": "Hi!"}', reasoning=""
        )

        with patch("sortai.llm_client.LMStudioClient.from_config", return_value=mock_client):
            runner = CliRunner()
            runner.invoke(
                main,
                ["--config", str(config_file), "ping"],
                catch_exceptions=False,
            )

        mock_client.load_model.assert_called_once()

    def test_ping_skips_load_model_when_ttl_set(self, config_file_with_ttl: Path) -> None:
        mock_client = MagicMock()
        mock_client.complete_structured.return_value = LLMResponse(
            content='{"message": "Hi!"}', reasoning=""
        )

        with patch("sortai.llm_client.LMStudioClient.from_config", return_value=mock_client):
            runner = CliRunner()
            runner.invoke(
                main,
                ["--config", str(config_file_with_ttl), "ping"],
                catch_exceptions=False,
            )

        mock_client.load_model.assert_not_called()


class TestDashboardCommand:
    def test_log_file_option_sets_up_file_logging(self, config_file: Path, tmp_path: Path) -> None:
        log_file = tmp_path / "dashboard.log"

        with patch("sortai.dashboard_server.run") as mock_run, \
             patch("sortai.logging_setup.setup_file_logging") as mock_setup:
            runner = CliRunner()
            result = runner.invoke(
                main,
                ["--config", str(config_file), "dashboard", "--no-browser", "--log-file", str(log_file)],
                catch_exceptions=False,
            )

        assert result.exit_code == 0, result.output
        mock_setup.assert_called_once_with(log_file)
        mock_run.assert_called_once()
        assert mock_run.call_args.kwargs["uvicorn_log_config"] is None

    def test_without_log_file_no_logging_setup(self, config_file: Path) -> None:
        from sortai.dashboard_server import _UNSET

        with patch("sortai.dashboard_server.run") as mock_run, \
             patch("sortai.logging_setup.setup_file_logging") as mock_setup:
            runner = CliRunner()
            result = runner.invoke(
                main,
                ["--config", str(config_file), "dashboard", "--no-browser"],
                catch_exceptions=False,
            )

        assert result.exit_code == 0, result.output
        mock_setup.assert_not_called()
        assert mock_run.call_args.kwargs["uvicorn_log_config"] is _UNSET
