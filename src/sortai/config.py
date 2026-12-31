"""Configuration loading and validation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class LMStudioConfig:
    base_url: str = "http://localhost:1234"
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 2048
    context_length: Optional[int] = None
    model_ttl: Optional[int] = None
    use_vision: bool = False
    vision_max_pages: int = 5


@dataclass
class DashboardConfig:
    staging_dir: Optional[Path] = None   # default: inbox.parent / "_review"
    rejected_dir: Optional[Path] = None  # default: inbox.parent / "_rejected"
    port: int = 8765
    auto_open_browser: bool = True


@dataclass
class StartupConfig:
    """How long to wait for late-mounting inbox/archive drives (tray app only)."""

    wait_timeout: float = 0.0  # 0 = wait forever
    wait_interval: float = 5.0


@dataclass
class Config:
    inbox: Path = field(default_factory=lambda: Path("."))
    archive: Path = field(default_factory=lambda: Path("."))
    prompts_dir: Path = field(default_factory=lambda: Path("prompts"))
    log_file: Path = field(default_factory=lambda: Path("logs/sortai.jsonl"))
    dry_run: bool = False
    review_mode: bool = False
    enable_memory: bool = True
    max_navigate_depth: int = 10
    folder_description_filename: str = "folder-description.md"
    subfolder_preview_count: int = 5
    lm_studio: LMStudioConfig = field(default_factory=LMStudioConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    startup: StartupConfig = field(default_factory=StartupConfig)
    benchmark_dir: Optional[Path] = None  # private data of 'sortai benchmark'

    # ------------------------------------------------------------------
    # Derived paths
    # ------------------------------------------------------------------

    @property
    def staging_dir(self) -> Path:
        """Where review-mode files are staged (dashboard override or default)."""
        return self.dashboard.staging_dir or self.inbox.parent / "_review"

    @property
    def rejected_dir(self) -> Path:
        """Where rejected files are moved (dashboard override or default)."""
        return self.dashboard.rejected_dir or self.inbox.parent / "_rejected"

    @property
    def queue_path(self) -> Path:
        """Path of the persisted review queue (next to the log file)."""
        return self.log_file.parent / "review_queue.json"

    @property
    def memory_path(self) -> Path:
        """Path of the classification-memory rules file (in the archive root)."""
        return self.archive / "classification-memory.md"

    @property
    def report_path(self) -> Path:
        """Path of the HTML audit report (derived from the log file name)."""
        return self.log_file.with_name(self.log_file.stem + "_report.html")

    @classmethod
    def load(cls, path: Path, *, require_paths: bool = True) -> "Config":
        """Load and validate *path*.

        Set *require_paths* to False to accept a missing inbox/archive — used by
        the tray app, which waits for late-mounting drives instead of failing.
        """
        if not path.exists():
            raise FileNotFoundError(
                f"Config file not found: {path}\n"
                f"Copy config/config.example.toml to {path} and fill in your paths."
            )
        with open(path, "rb") as f:
            raw = tomllib.load(f)

        lms_raw = raw.get("lm_studio", {})
        lms = LMStudioConfig(
            base_url=lms_raw.get("base_url", "http://localhost:1234"),
            model=lms_raw.get("model", ""),
            temperature=lms_raw.get("temperature", 0.2),
            max_tokens=lms_raw.get("max_tokens", 2048),
            context_length=lms_raw.get("context_length", None),
            model_ttl=lms_raw.get("model_ttl", None),
            use_vision=lms_raw.get("use_vision", False),
            vision_max_pages=lms_raw.get("vision_max_pages", 5),
        )

        su_raw = raw.get("startup", {})
        startup = StartupConfig(
            wait_timeout=su_raw.get("wait_timeout", 0.0),
            wait_interval=su_raw.get("wait_interval", 5.0),
        )

        rv_raw = raw.get("dashboard", {})
        dashboard = DashboardConfig(
            staging_dir=Path(rv_raw["staging_dir"]) if "staging_dir" in rv_raw else None,
            rejected_dir=Path(rv_raw["rejected_dir"]) if "rejected_dir" in rv_raw else None,
            port=rv_raw.get("port", 8765),
            auto_open_browser=rv_raw.get("auto_open_browser", True),
        )

        benchmark_dir = raw.get("benchmark", {}).get("dir")

        cfg = cls(
            inbox=Path(raw["inbox"]),
            archive=Path(raw["archive"]),
            prompts_dir=Path(raw.get("prompts_dir", "prompts")),
            log_file=Path(raw.get("log_file", "logs/sortai.jsonl")),
            dry_run=raw.get("dry_run", False),
            review_mode=raw.get("review_mode", False),
            enable_memory=raw.get("enable_memory", True),
            max_navigate_depth=raw.get("max_navigate_depth", 10),
            folder_description_filename=raw.get("folder_description_filename", "folder-description.md"),
            subfolder_preview_count=raw.get("subfolder_preview_count", 5),
            lm_studio=lms,
            dashboard=dashboard,
            startup=startup,
            benchmark_dir=Path(benchmark_dir) if benchmark_dir else None,
        )
        cfg._validate(require_paths=require_paths)
        return cfg

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def missing_required_paths(self) -> "list[Path]":
        """Which of inbox/archive are not present right now."""
        from sortai.startup import missing_paths

        return missing_paths([self.inbox, self.archive])

    def _setting_errors(self) -> "list[str]":
        """Errors that no amount of waiting can fix."""
        errors = []
        if not self.lm_studio.model:
            errors.append("lm_studio.model must be set")
        if self.startup.wait_interval <= 0:
            errors.append(
                f"startup.wait_interval must be greater than 0: {self.startup.wait_interval}"
            )
        if self.startup.wait_timeout < 0:
            errors.append(
                f"startup.wait_timeout must not be negative: {self.startup.wait_timeout}"
            )
        return errors

    def _validate(self, *, require_paths: bool = True) -> None:
        errors = []
        if require_paths:
            missing = self.missing_required_paths()
            if self.inbox in missing:
                errors.append(f"inbox path does not exist: {self.inbox}")
            if self.archive in missing:
                errors.append(f"archive path does not exist: {self.archive}")
        errors.extend(self._setting_errors())
        if errors:
            raise ValueError("Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))
