# sortAI

Automatically sort PDFs into an existing folder hierarchy using a locally-running LLM. sortAI reads each document, navigates your archive structure, picks the right folder, and generates an appropriate filename — all without moving anything to the cloud.

## How it works

1. **Extract** — reads the text content of a PDF
2. **Navigate** — traverses your archive folder tree to find the best target
3. **Name** — generates a descriptive filename
4. **Move** — places the file

An LM Studio server provides the local LLM.

## Requirements

- Python 3.11+
- [LM Studio](https://lmstudio.ai/) running locally

## Getting started

```bash
# Clone and enter the repo
git clone https://github.com/Martin-Oehler/sortAI.git
cd sortAI

# Create a virtual environment and install
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Create your config file
cp config/config.example.toml config/config.toml
# Edit config/config.toml with your inbox path, archive path, and LM Studio settings
```

### Setting up LM Studio

1. Download and install [LM Studio](https://lmstudio.ai/).
2. Download a model inside LM Studio (e.g. `google/gemma-4-e4b`).
3. Set the downloaded model's identifier as `model` in `config/config.toml`.
4. Start the local server:
   - Click the **Developer** tab in the left sidebar.
   - Click the toggle next to **Status: Stopped** to start the server.
   - The status should change to **Running** on port `1234`.
5. Verify the connection:
   ```bash
   sortai ping
   ```
   You should see the model load and a short response from the LLM.

### Configuration

`config/config.toml` (copy from `config/config.example.toml`):

```toml
inbox       = "/path/to/inbox"      # folder to watch for incoming PDFs
archive     = "/path/to/archive"    # root of your existing document archive
log_file    = "logs/sortai.jsonl"
dry_run     = false                 # simulate without moving files
review_mode = false                 # stage all files for human review instead of auto-moving

[lm_studio]
base_url    = "http://localhost:1234"
model       = "your-model-id"
temperature = 0.2
max_tokens  = 2048
```

## CLI reference

```
sortai [--config FILE] [--dry-run] [--review] COMMAND
```

| Command | Description |
|---------|-------------|
| `sortai config` | Print current configuration |
| `sortai extract PDF_FILE [-n MAX_CHARS]` | Extract and display text from a PDF |
| `sortai tree` | Print the archive folder tree |
| `sortai ping` | Test LM Studio connection (load model, send hello) |
| `sortai process PDF_FILE [--verbose]` | Run the full sort pipeline on a single PDF |
| `sortai watch [--once] [--verbose]` | Watch inbox and auto-process new PDFs |
| `sortai dashboard [--port PORT] [--no-browser] [--watch] [--log-file FILE]` | Start the review dashboard web server |
| `sortai log [-n N]` | Show recent sort decisions |
| `sortai report` | Regenerate the HTML audit report |
| `sortai validate sample OUTPUT [-n N]` | Sample N PDFs from archive into a test set file |
| `sortai validate run TEST_SET_FILE [--verbose]` | Run the pipeline against a test set and score accuracy |
| `sortai benchmark setup [-n N]` | Freeze a private benchmark set (owner only) |
| `sortai benchmark run [--repeat N] [--final]` | Sort the frozen set and print only scores |
| `sortai benchmark score RUN` | Print a run's scores again, with the latest verdicts |
| `sortai benchmark compare FIRST SECOND` | Count documents sorted better or worse in the second run |
| `sortai benchmark review` | Judge disagreements in the browser (owner only) |
| `sortai benchmark refresh` | Update the set after reorganizing the archive (owner only) |

**Examples**

```bash
# Preview the first 1000 characters of a document
sortai extract ~/Downloads/invoice.pdf -n 1000

# Show the archive folder structure
sortai tree

# Test the LM Studio connection
sortai ping

# Simulate a sort without moving files
sortai --dry-run process ~/Downloads/invoice.pdf

# Stage a single file for review instead of auto-moving
sortai --review process ~/Downloads/invoice.pdf

# Create a validation test set (20 randomly sampled PDFs from the archive)
sortai validate sample my_test_set.json -n 20

# Evaluate sorting accuracy against the test set (no files are moved)
sortai validate run my_test_set.json
```

## Interactive dashboard

The interactive dashboard shows a history log of past document classifications. In review mode, documents are added to the staging area in which LLM decisions can be inspected before files are moved. It is a persistent local web server that can run at any time, independently of the watcher.

### Workflow

1. **Start the dashboard** (keep it running in one terminal):
   ```bash
   sortai dashboard
   # Opens http://localhost:8765 in your browser automatically
   ```
   Pass `--watch` to also watch the inbox from the same process, and `--log-file logs/dashboard.log` to additionally write logs to a rotating file (10 MB × 3 files) — useful when running unattended.

2. **Watch in review mode** (in another terminal):
   ```bash
   sortai watch --review
   # or set review_mode = true in config.toml and just run: sortai watch
   ```
   Instead of moving files directly, the watcher places each incoming PDF in a `_review/` staging folder and adds an entry to `logs/review_queue.json`.

   The `--review` flag is also available globally, so you can use it with `process` to stage a single file:
   ```bash
   sortai --review process ~/Downloads/invoice.pdf
   ```

3. **Review in the browser**: staged items appear in the "Needs Review" section at the top. Click a row to preview the PDF. Press **Accept ✓** (or `Y`) to move the file to the proposed archive location, or **Reject ✗** (or `N`) to move it to `_rejected/`.

4. The history log below shows all past decisions (auto-accepted items from normal watch mode as well as accepted/rejected review items), updated live as files are processed.

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `J` / `K` | Move focus down / up |
| `Y` | Accept focused staged item |
| `N` | Reject focused staged item |

### Dashboard configuration

```toml
[dashboard]
port = 8765
auto_open_browser = true
# staging_dir  = "/path/to/_review"    # default: inbox parent / "_review"
# rejected_dir = "/path/to/_rejected"  # default: inbox parent / "_rejected"
```

## Autostart

To run the dashboard (with inbox watching) automatically on startup, use the platform-specific files in [`deploy/`](deploy/README.md).

### Windows (system tray app)

Runs the dashboard as a background app with a tray icon — no console window.

1. Install the tray extras:
   ```bat
   pip install -e ".[tray]"
   ```
2. Install the autostart shortcut (and start immediately):
   ```bat
   powershell -ExecutionPolicy Bypass -File deploy\windows\install-autostart.ps1 -StartNow
   ```
3. A sortAI icon appears in the system tray with **Open Dashboard** and **Quit**. It starts at every logon; logs go to `logs\dashboard.log` (rotating, 10 MB × 3). Remove with `deploy\windows\uninstall-autostart.ps1`.

#### Late-mounting drives (Cryptomator, network shares, cloud sync)

If your `archive` or `inbox` is on a drive that mounts *after* logon, the tray icon still appears
right away — its tooltip reads *"waiting for archive…"* and **Open Dashboard** stays greyed out
until the drive shows up, at which point the dashboard and inbox watcher start on their own.
Progress is logged to `logs\dashboard.log`. No startup delay in the shortcut is needed.

By default it waits indefinitely, since an encrypted vault may need a password typed by hand.
Tune this with the [`[startup]` section](#startup-configuration); if a finite `wait_timeout`
expires, the icon stays alive and offers **Retry now**.

### Startup configuration

```toml
[startup]
wait_timeout = 0   # seconds to wait for inbox/archive; 0 = forever
wait_interval = 5  # seconds between checks
```

Used by the tray app at startup only — `sortai sort`, `watch` and `dashboard` still fail immediately with a
clear error when a configured path is missing.

### Linux (systemd user service)

1. Edit `deploy/linux/sortai.service` — replace `/home/youruser/sortAI` with your project path.
2. Install and enable:
   ```bash
   mkdir -p ~/.config/systemd/user
   cp deploy/linux/sortai.service ~/.config/systemd/user/
   systemctl --user enable --now sortai
   ```

### macOS (launchd LaunchAgent)

1. Edit `deploy/macos/com.sortai.dashboard.plist` — replace `/Users/youruser/sortAI` (three occurrences) with your project path.
2. Load the agent:
   ```bash
   cp deploy/macos/com.sortai.dashboard.plist ~/Library/LaunchAgents/
   launchctl load ~/Library/LaunchAgents/com.sortai.dashboard.plist
   ```

See [`deploy/README.md`](deploy/README.md) for full instructions, management commands, and troubleshooting tips.

## Validation

The `validate` commands let you measure how well sortAI sorts documents by comparing its decisions against your existing archive layout.

```bash
# Step 1: sample PDFs already sorted in your archive
sortai validate sample test_set.json -n 50

# Step 2: run the pipeline in dry-run mode and score the results
sortai validate run test_set.json

# Example output:
# ┌── Validation Results ──────────────────────────────────┐
# │  # │ File            │ Ground Truth │ Predicted  │ ✓  │
# │  1 │ statement.pdf   │ bank/2024    │ bank/2024  │ ✓  │
# │  2 │ contract.pdf    │ legal        │ legal/misc │ ~  │
# └────────────────────────────────────────────────────────┘
# Accuracy: 42/50 (84.0%) exact  |  47/50 (94.0%) partial  |  0 error(s)
```

The test set and the results hold file names, folder names and document summaries, so never commit them. For Claude, `validate` only runs on made-up documents. To track quality over time, use the benchmark.

## Benchmark

`sortai benchmark` measures sorting quality on your real documents without showing them to anyone. An AI agent can start a run to measure a change, and it sees only scores.

### Set it up once

1. Choose a folder named `sortai-benchmark` outside the archive and outside this repository, and enter it in `config/config.toml`. It will hold a copy of your archive, so if your archive is on an encrypted drive, put it there too.
   ```toml
   [benchmark]
   dir = "D:/private/sortai-benchmark"
   ```
2. Run these in your own terminal. A run takes as long as sorting that many documents.
   ```bash
   sortai benchmark setup            # picks 100 random PDFs, about 70 for tuning and 30 held back
   sortai benchmark run --repeat 2   # the baseline, twice to see how much scores vary
   sortai benchmark review           # judge the answers that differ from your archive
   sortai benchmark score 1          # the baseline with your verdicts
   ```

`setup` first says how much space the copy takes. `--names-only` copies only the names of the other documents. That is enough for the current sorting, but not for a mode in which the model opens other files.

### Measure a change

```bash
sortai benchmark run
sortai benchmark compare 1 2     # run 1 against run 2, document by document
```

Run it from the checkout with the change, because code comes from the installed or `PYTHONPATH` checkout and prompts from the current directory. For a worktree, pass the main checkout's config:

```bash
PYTHONPATH="$PWD/src" python -m sortai --config /path/to/main/config/config.toml benchmark run
```

The scores are also saved in `benchmark-results/`. That file holds only what is printed, but this repository may be public, so commit it only if you want the scores to be.

| Score | Meaning |
|-------|---------|
| `correct` | An accepted folder |
| `near` | On the right branch, but too high or too deep |
| `wrong` | Another branch |
| `no_result` | sortAI gave up or failed. The `failed_` lines count where and why |
| `disagreements_not_reviewed` | Answers without your verdict. Until you review them, the real score may be higher |

`--final` uses the held-back documents. Use it rarely, for example before merging, so that sortAI isn't tuned to them. `final_runs_so_far` counts these runs.

### Reorganizing the archive

The set is a snapshot of the archive, with the folder descriptions and the classification memory. Moving or renaming things in the archive doesn't affect it. When you want to measure against the new structure, run `sortai benchmark refresh`. It finds the same documents by their content, takes over their new folders and as many of your verdicts as possible, and saves a new version of the set. Changed folder descriptions and memory rules also only count after a refresh. Scores of different versions aren't comparable, so run the baseline again.

The model doesn't see where a benchmark document is filed: the copies have numbers as names, and the snapshot leaves out the documents themselves and exact copies of them. Two hints can remain: a memory rule that sortAI learned from one of these documents, and a second version of a document that isn't an exact copy, such as another scan.

### What protects your documents

By design:

- The benchmark commands print only fixed sentences with numbers, and a fixed list of settings such as the model name. Everything else, including error texts and output of libraries, goes to `private-output.log` in the benchmark folder.
- `setup`, `refresh`, `review` and `run --final` refuse to run in a Claude Code shell.
- The review page is only reachable from your PC, at a secret address that is not printed.

Only rules, which a session could get around:

- `.claude/settings.json` denies Claude's file tools and commands that name the `sortai-benchmark` folder. It doesn't stop a script that reads the folder without naming it, or sessions in other projects. For those, copy the `deny` list to `~/.claude/settings.json`.
- An agent that changes sortAI's code could make a run save or send more. `claude.md` forbids it. Read changes to `benchmark*.py` with that in mind.
- Your archive, the sortAI logs and LM Studio's logs hold document content, too. Any program running under your account can read them.

## Giving the LLM more context

By default the LLM sees only the names of available sub-folders at each navigation step. Two optional mechanisms provide richer context:

### Subfolder previews

Each listed folder automatically shows a sample of its own sub-folders, helping the LLM understand the folder's internal structure:

```
- invoices (contains: 2024, 2023, 2022)
- contracts (contains: active, archived)
- bank-statements
```

Control the number of sub-folders shown with `subfolder_preview_count` (default: 5, set to 0 to disable).

### Folder descriptions

Place a `folder-description.md` file inside any folder to give the LLM a plain-language description of what belongs there:

```
# archive/invoices/folder-description.md
Supplier, utility, and service invoices sorted by calendar year.
```

The description is appended to the folder's entry in the navigation prompt:

```
- invoices (contains: 2024, 2023, 2022) — Supplier, utility, and service invoices sorted by calendar year.
```

Both the filename and the subfolder preview count are configurable in `config/config.toml`:

```toml
folder_description_filename = "folder-description.md"
subfolder_preview_count = 5
```

## Running the tests

```bash
pytest tests/
```

Run with verbose output and coverage:

```bash
pytest tests/ -v --cov=src/sortai
```

The tests need no LLM and no existing archive. They also run on every pull request, on Linux and Windows.

## Automated pull request reviews

Claude reads every pull request and comments on the problems it finds. The **Claude review** check turns red on a serious finding, and also when the review could not finish. It skips drafts and pull requests from forks.

The agent working on the pull request fixes the findings and pushes, which starts the next review. After three reviews in a row with findings, no further review runs until the owner decides how to go on. The label `more-review-rounds` lifts that limit for one pull request.

The review runs on a Claude subscription. It needs a token from `claude setup-token`, saved as the repository secret `CLAUDE_CODE_OAUTH_TOKEN`. The token is valid for one year.

If you disagree with a finding, reply to its comment with the reason, then re-run all jobs of the check. The next review takes your reply into account.

## License

MIT — see [LICENSE](LICENSE).
