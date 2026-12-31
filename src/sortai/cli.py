"""Command-line interface for sortAI."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.tree import Tree

console = Console()

DEFAULT_CONFIG = Path("config/config.toml")


def _load_config(config_path: Path, dry_run_override: bool, review_mode_override: bool = False):
    """Load config, applying CLI overrides if set."""
    from sortai.config import Config

    cfg = Config.load(config_path)
    if dry_run_override:
        cfg.dry_run = True
    if review_mode_override:
        cfg.review_mode = True
    return cfg


@click.group()
@click.option(
    "--config",
    "config_path",
    default=str(DEFAULT_CONFIG),
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Path to config.toml",
)
@click.option("--dry-run", is_flag=True, default=False, help="Simulate actions without moving files.")
@click.option("--review", "review_mode", is_flag=True, default=False, help="Stage files for human review instead of auto-moving.")
@click.pass_context
def main(ctx: click.Context, config_path: Path, dry_run: bool, review_mode: bool) -> None:
    """sortAI — sort documents into an archive using an LLM."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path
    ctx.obj["dry_run"] = dry_run
    ctx.obj["review_mode"] = review_mode


@main.command("config")
@click.pass_context
def show_config(ctx: click.Context) -> None:
    """Show the current configuration."""
    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])

    table = Table(title="sortAI configuration", show_header=False)
    table.add_column("Key", style="bold cyan")
    table.add_column("Value")

    table.add_row("inbox", str(cfg.inbox))
    table.add_row("archive", str(cfg.archive))
    table.add_row("prompts_dir", str(cfg.prompts_dir))
    table.add_row("log_file", str(cfg.log_file))
    table.add_row("dry_run", str(cfg.dry_run))
    table.add_row("review_mode", str(cfg.review_mode))
    table.add_row("max_navigate_depth", str(cfg.max_navigate_depth))
    table.add_row("folder_description_filename", cfg.folder_description_filename)
    table.add_row("subfolder_preview_count", str(cfg.subfolder_preview_count))
    table.add_row("lm_studio.base_url", cfg.lm_studio.base_url)
    table.add_row("lm_studio.model", cfg.lm_studio.model)
    table.add_row("lm_studio.temperature", str(cfg.lm_studio.temperature))
    table.add_row("lm_studio.max_tokens", str(cfg.lm_studio.max_tokens))
    table.add_row("lm_studio.context_length", str(cfg.lm_studio.context_length))
    table.add_row("lm_studio.model_ttl", str(cfg.lm_studio.model_ttl))
    table.add_row("lm_studio.use_vision", str(cfg.lm_studio.use_vision))
    table.add_row("lm_studio.vision_max_pages", str(cfg.lm_studio.vision_max_pages))
    table.add_row("dashboard.staging_dir", str(cfg.dashboard.staging_dir))
    table.add_row("dashboard.rejected_dir", str(cfg.dashboard.rejected_dir))
    table.add_row("dashboard.port", str(cfg.dashboard.port))
    table.add_row("benchmark.dir", str(cfg.benchmark_dir))
    table.add_row("dashboard.auto_open_browser", str(cfg.dashboard.auto_open_browser))

    console.print(table)


@main.command("extract")
@click.argument("pdf_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-n", "max_chars", default=500, show_default=True, help="Max characters of extracted text to display.")
@click.pass_context
def extract_pdf(ctx: click.Context, pdf_file: Path, max_chars: int) -> None:
    """Extract and display text content from a PDF."""
    from sortai.pdf_reader import extract_text

    text = extract_text(pdf_file)
    console.print(f"\n[bold cyan]Extracted text[/bold cyan] ({len(text)} chars total):\n")
    console.print(text[:max_chars])
    if len(text) > max_chars:
        console.print(f"\n[dim]… {len(text) - max_chars} more chars omitted[/dim]")


def _build_rich_tree(branch: Tree, path: Path) -> None:
    from sortai.folder_navigator import list_children

    for name in list_children(path):
        sub = branch.add(f"[green]{name}[/green]")
        _build_rich_tree(sub, path / name)


@main.command("tree")
@click.pass_context
def show_tree(ctx: click.Context) -> None:
    """Pretty-print the document archive folder tree."""
    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
    root = Tree(f"[bold]{cfg.archive}[/bold]")
    _build_rich_tree(root, cfg.archive)
    console.print(root)


@main.command("ping")
@click.pass_context
def ping_lm_studio(ctx: click.Context) -> None:
    """Test LM Studio connection: load model, send hello, print response."""
    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
    from sortai.llm_client import LMStudioClient

    client = LMStudioClient.from_config(cfg)

    ping_schema = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
        "additionalProperties": False,
    }

    try:
        if cfg.lm_studio.model_ttl is None:
            console.print(f"[cyan]Loading model[/cyan] [bold]{cfg.lm_studio.model}[/bold] …")
            client.load_model()
        console.print("[cyan]Sending hello…[/cyan]")
        raw = client.complete_structured(
            'Reply with a single short greeting sentence in JSON, e.g. {"message": "Hello!"}',
            ping_schema,
        ).content
        import json as _json
        reply = _json.loads(raw).get("message", raw)
        console.print(f"\n[bold green]Response:[/bold green] {reply}\n")
    except RuntimeError as exc:
        console.print(f"\n[bold red]Error:[/bold red] {exc}")
        raise SystemExit(1)


@main.command("process")
@click.argument("pdf_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--verbose", "-v", is_flag=True, default=False, help="Print full prompt/response for each LLM call.")
@click.pass_context
def process_pdf(ctx: click.Context, pdf_file: Path, verbose: bool) -> None:
    """Run the full LLM pipeline on a single PDF (prints proposed destination)."""
    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
    from sortai.llm_client import LMStudioClient
    from sortai.processor import process_document

    client = LMStudioClient.from_config(cfg)

    review_store = None
    if cfg.review_mode:
        from sortai.review_store import ReviewStore

        review_store = ReviewStore(cfg.queue_path)

    try:
        console.print(f"[cyan]Processing[/cyan] {pdf_file.name} …")
        outcome = process_document(
            cfg,
            client,
            pdf_file,
            review_store=review_store,
            verbose=verbose,
        )
    except RuntimeError as exc:
        console.print(f"\n[bold red]Error:[/bold red] {exc}")
        raise SystemExit(1)

    label = "[dim](dry run)[/dim] " if outcome.dry_run else ""
    if outcome.status == "error":
        console.print(f"\n[yellow]Cannot classify:[/yellow] {outcome.error_reason}")
        raise SystemExit(2)
    if outcome.status == "staged":
        console.print(
            f"[yellow]⚠ Staged for review:[/yellow] {label}{pdf_file.name} → [dim]{outcome.final_path}[/dim]"
        )
    else:
        console.print(f"\n[bold green]->[/bold green] {label}{outcome.final_path}")
        console.print(f"[dim]Report: {cfg.report_path}[/dim]\n")


@main.command("log")
@click.option("-n", "count", default=20, show_default=True, help="Number of recent entries to show.")
@click.pass_context
def show_log(ctx: click.Context, count: int) -> None:
    """Show recent sort decisions from the log."""
    from sortai.file_ops import load_jsonl_entries
    from sortai.report import dest_label

    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
    log_path = cfg.log_file

    if not log_path.exists():
        console.print("[yellow]No log file found. Run 'sortai process' first.[/yellow]")
        return

    entries = load_jsonl_entries(log_path)
    recent = entries[-count:]

    table = Table(
        title=f"sortAI log — last {len(recent)} of {len(entries)} entries",
        show_lines=True,
    )
    table.add_column("Timestamp", style="dim", no_wrap=True)
    table.add_column("Original", style="cyan")
    table.add_column("Destination", style="green")
    table.add_column("Summary")
    table.add_column("Dry", justify="center")
    table.add_column("Err", justify="center")

    for e in recent:
        orig = Path(e.get("original_path", "")).name
        ts = e.get("timestamp", "")[:19]
        dry_marker = "[yellow]Y[/yellow]" if e.get("dry_run") else "N"
        if e.get("error"):
            raw = e.get("error_reason", "")
            summary_cell = "[red]" + (raw[:80] + ("…" if len(raw) > 80 else "")) + "[/red]"
            dest_cell = "[red]classification error[/red]"
            err_marker = "[red]Y[/red]"
        else:
            dest_cell = dest_label(e.get("new_path", ""), e.get("archive_root"))
            raw = e.get("summary", "")
            summary_cell = raw[:80] + ("…" if len(raw) > 80 else "")
            err_marker = "N"
        table.add_row(ts, orig, dest_cell, summary_cell, dry_marker, err_marker)

    console.print(table)


@main.command("report")
@click.pass_context
def generate_report(ctx: click.Context) -> None:
    """Regenerate the HTML audit report from the existing JSONL log."""
    from sortai.report import render_html_report

    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
    log_path = cfg.log_file

    if not log_path.exists():
        console.print(f"[yellow]No log file found at[/yellow] {log_path}")
        raise SystemExit(1)

    render_html_report(log_path)
    console.print(f"[bold green]Report written:[/bold green] {cfg.report_path}")


@main.command("watch")
@click.option("--once", is_flag=True, default=False, help="Process existing files then exit.")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Print full prompt/response for each LLM call.")
@click.option("--review", "review_mode", is_flag=True, default=False, help="Stage files for human review instead of auto-moving.")
@click.pass_context
def watch_inbox(ctx: click.Context, once: bool, verbose: bool, review_mode: bool) -> None:
    """Monitor the inbox folder and process new PDFs automatically."""
    from sortai.review_store import ReviewStore
    from sortai.watcher import Watcher

    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])

    effective_review = review_mode or cfg.review_mode
    review_store = None
    if effective_review:
        review_store = ReviewStore(cfg.queue_path)
        console.print(f"[yellow]Review mode:[/yellow] files will be staged for approval. Queue: {cfg.queue_path}")

    watcher = Watcher(cfg, verbose=verbose, review_mode=effective_review, review_store=review_store)

    if once:
        watcher.run_once()
    else:
        try:
            watcher.watch()
        except FileNotFoundError as exc:
            raise click.ClickException(str(exc)) from exc


@main.command("dashboard")
@click.option("--port", default=None, type=int, help="Port to listen on (default: from config or 8765).")
@click.option("--no-browser", is_flag=True, default=False, help="Do not open browser automatically.")
@click.option("--watch", "watch_mode", is_flag=True, default=False, help="Also watch the inbox for new PDFs.")
@click.option(
    "--log-file",
    "log_file",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write logs to this file (rotating, 10 MB × 3).",
)
@click.pass_context
def start_dashboard(
    ctx: click.Context, port: int | None, no_browser: bool, watch_mode: bool, log_file: Path | None
) -> None:
    """Start the review dashboard web server."""
    from sortai.dashboard_server import _UNSET, build_runtime
    from sortai.dashboard_server import run as run_dashboard

    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])

    uvicorn_log_config = _UNSET
    if log_file is not None:
        from sortai.logging_setup import setup_file_logging

        setup_file_logging(log_file)
        uvicorn_log_config = None
        console.print(f"[dim]Logging to[/dim] {log_file}")

    review_store, effective_port, watcher, pipeline_sem = build_runtime(
        cfg,
        port=port,
        watch=watch_mode,
        review_mode=ctx.obj["review_mode"] or cfg.review_mode,
    )
    open_browser = (not no_browser) and cfg.dashboard.auto_open_browser

    if watcher is not None:
        console.print(f"[yellow]Watching[/yellow] {cfg.inbox} for new PDFs.")

    console.print(
        f"[bold green]Dashboard[/bold green] starting at "
        f"[cyan]http://localhost:{effective_port}[/cyan] — press Ctrl-C to stop."
    )
    run_dashboard(
        cfg,
        review_store,
        port=effective_port,
        open_browser=open_browser,
        watcher=watcher,
        pipeline_sem=pipeline_sem,
        uvicorn_log_config=uvicorn_log_config,
    )


# ---------------------------------------------------------------------------
# Validate command group
# ---------------------------------------------------------------------------

@main.group("validate")
@click.pass_context
def validate_group(ctx: click.Context) -> None:
    """Validate pipeline accuracy against ground-truth sorted documents.

    Prints names and content of the documents. 'sortai benchmark' prints only scores.
    """
    from sortai.benchmark_privacy import BenchmarkError, is_made_up, refuse_claude, started_by_claude

    if started_by_claude():
        cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
        try:
            refuse_claude(is_made_up(cfg.archive))
        except BenchmarkError as exc:
            raise click.ClickException(str(exc)) from None


@validate_group.command("sample")
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "-n", "count",
    default=20,
    show_default=True,
    help="Number of PDFs to randomly sample from the archive.",
)
@click.pass_context
def validate_sample(ctx: click.Context, output: Path, count: int) -> None:
    """Sample N PDFs from the archive and write a test set JSON file.

    OUTPUT is the path where the test set will be written.
    Each sampled file's current folder is recorded as ground truth.
    """
    from sortai.validator import sample_pdfs, write_test_set

    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
    console.print(f"[cyan]Scanning archive:[/cyan] {cfg.archive}")
    try:
        test_set = sample_pdfs(cfg.archive, count)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise SystemExit(1)

    write_test_set(test_set, output)
    console.print(f"[bold green]Test set written:[/bold green] {output}")
    console.print(f"[dim]Sampled {test_set['n']} PDF(s) (requested {count}).[/dim]")


@validate_group.command("run")
@click.argument("test_set_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--verbose", "-v", is_flag=True, default=False, help="Show LLM summaries in the results table.")
@click.pass_context
def validate_run(ctx: click.Context, test_set_file: Path, verbose: bool) -> None:
    """Run the pipeline against a test set and report accuracy.

    TEST_SET_FILE is a JSON file produced by 'sortai validate sample'.
    Files are never moved — the pipeline always runs in dry-run mode.
    """
    import json as _json
    import subprocess as _sp
    from datetime import datetime as _dt

    from sortai.validator import load_test_set, print_results_table, print_score, run_validation

    cfg = _load_config(ctx.obj["config_path"], ctx.obj["dry_run"], ctx.obj["review_mode"])
    test_set = load_test_set(test_set_file)

    from pathlib import Path as _Path
    archive_root = _Path(test_set["archive_root"])
    console.print(
        f"[cyan]Validating[/cyan] {test_set['n']} file(s) against archive: {archive_root}"
    )
    if cfg.archive.resolve() != archive_root.resolve():
        console.print(
            f"[yellow]Warning:[/yellow] test set archive_root ({archive_root}) "
            f"differs from config archive ({cfg.archive})."
        )

    try:
        results = run_validation(test_set, cfg, verbose=verbose, console=console)
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise SystemExit(1)

    print_results_table(results, verbose=verbose, console=console)
    print_score(results, console=console)

    timestamp = _dt.now().strftime("%Y%m%d_%H%M%S")
    results_path = test_set_file.parent / f"{test_set_file.stem}_results_{timestamp}.json"
    results_path.write_text(
        _json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    console.print(f"[dim]Results written:[/dim] {results_path}")

    total = len(results)
    exact = sum(1 for r in results if r["exact_match"])
    partial = sum(1 for r in results if r["prefix_match"])
    errors = sum(1 for r in results if r["error"])

    try:
        git_commit = _sp.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        git_commit = "unknown"

    times = [r["elapsed_seconds"] for r in results if not r["error"]]

    history_path = test_set_file.parent / f"{test_set_file.stem}_history.json"
    history = _json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    history.append({
        "timestamp": _dt.now().isoformat(),
        "git_commit": git_commit,
        "total": total,
        "exact": exact,
        "partial": partial,
        "errors": errors,
        "exact_pct": round(exact / total, 4) if total else 0,
        "partial_pct": round(partial / total, 4) if total else 0,
        "time_min_s": round(min(times), 2) if times else None,
        "time_max_s": round(max(times), 2) if times else None,
        "time_avg_s": round(sum(times) / len(times), 2) if times else None,
        "results_file": results_path.name,
    })
    history_path.write_text(_json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[dim]History updated:[/dim]  {history_path}")


# ---------------------------------------------------------------------------
# Benchmark command group
# ---------------------------------------------------------------------------

@main.group("benchmark")
def benchmark_group() -> None:
    """Measure sorting quality on private documents, printing only scores."""


def _module(name: str):
    """Import late, so that even warnings of imported libraries are kept private."""
    from importlib import import_module

    return import_module(f"sortai.{name}")


def _run_benchmark(ctx: click.Context, action, *, needs_archive: bool = False) -> None:
    """Run action(cfg, say) so that nothing but its numbers reaches the terminal."""
    from sortai.benchmark_privacy import BenchmarkError, run_privately
    from sortai.config import Config

    cfg = None

    def load() -> "Path | None":
        nonlocal cfg
        try:
            cfg = Config.load(ctx.obj["config_path"], require_paths=needs_archive)
        except Exception as exc:  # its text quotes paths
            raise BenchmarkError(
                "The config could not be loaded. The owner can run 'sortai config' to see why."
            ) from exc
        folder = cfg.benchmark_dir
        return folder / "private-output.log" if folder and folder.is_dir() else None

    raise SystemExit(run_privately(load, lambda say: action(cfg, say)))


@benchmark_group.command("setup")
@click.option("-n", "count", default=100, show_default=True, type=click.IntRange(min=10), help="Number of PDFs.")
@click.option("--names-only", is_flag=True, default=False, help="Save disk space: copy only the names of the other documents.")
@click.pass_context
def benchmark_setup(ctx: click.Context, count: int, names_only: bool) -> None:
    """Freeze a random set of PDFs and a copy of the archive around them. Owner only."""
    _run_benchmark(ctx, lambda cfg, say: _module("benchmark").setup(cfg, say, count, names_only), needs_archive=True)


@benchmark_group.command("refresh")
@click.option("--names-only", is_flag=True, default=False, help="Save disk space: copy only the names of the other documents.")
@click.pass_context
def benchmark_refresh(ctx: click.Context, names_only: bool) -> None:
    """Make a new version of the set after reorganizing the archive. Owner only."""
    _run_benchmark(ctx, lambda cfg, say: _module("benchmark").refresh(cfg, say, names_only), needs_archive=True)


@benchmark_group.command("review")
@click.pass_context
def benchmark_review(ctx: click.Context) -> None:
    """Judge the answers that differ from the archive, in the browser. Owner only."""
    _run_benchmark(ctx, lambda cfg, say: _module("benchmark_review").review(cfg, say))


@benchmark_group.command("run")
@click.option("--repeat", default=1, show_default=True, type=click.IntRange(1, 10), help="Sort the set several times to see how much scores vary.")
@click.option("--final", is_flag=True, default=False, help="Use the held-back documents. Owner only.")
@click.pass_context
def benchmark_run(ctx: click.Context, repeat: int, final: bool) -> None:
    """Sort the frozen set with the current code and print the scores."""
    _run_benchmark(ctx, lambda cfg, say: _module("benchmark").run(cfg, say, repeat, final))


@benchmark_group.command("score")
@click.argument("run", type=int)
@click.pass_context
def benchmark_score(ctx: click.Context, run: int) -> None:
    """Print the scores of a finished RUN again, using the latest verdicts."""
    _run_benchmark(ctx, lambda cfg, say: _module("benchmark").score(cfg, say, run))


@benchmark_group.command("compare")
@click.argument("first", type=int)
@click.argument("second", type=int)
@click.pass_context
def benchmark_compare(ctx: click.Context, first: int, second: int) -> None:
    """Count the documents that run SECOND sorts better or worse than run FIRST."""
    _run_benchmark(ctx, lambda cfg, say: _module("benchmark").compare(cfg, say, first, second))
