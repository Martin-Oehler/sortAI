# sortAI

Automatically sort PDFs into an existing folder hierarchy using a locally-running LLM. sortAI reads each document, navigates your archive structure, picks the right folder, and generates an appropriate filename — all without moving anything to the cloud.

## How it works

1. **Extract** — reads the text content of a PDF
2. **Summarize** — describes the document in a few sentences
3. **Explore** — opens folders and reads neighbouring files with tool calls, until it has found the best folder and a filename that fits there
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

The model needs tool calling (a hammer badge in LM Studio). It explores the archive in one conversation, so give it room: set its **Context Length** in LM Studio's default settings for the model to 16384 or more if your graphics memory allows it. With less, sortAI drops the oldest folder listings from the conversation when it gets full. The `sortai` config cannot set this while `model_ttl` is set.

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

The test set is a plain JSON file — commit it to track accuracy changes over time, or use it to compare different models and prompt configurations.

## How the model explores the archive

The model starts with the document, its summary and the upper levels of the folder tree, as many as fit into 4000 characters. It also gets a list of existing files that share unusual words with the document. Then it works with four tools, all limited to the archive:

| Tool | What it does |
|------|--------------|
| `search` | Finds files by words in their name or text, and shows the folders with the best matches |
| `list_folder` | Shows the sub-folders and up to 20 files of a folder |
| `read_file` | Shows the beginning of a PDF, txt or md file, or of up to 3 files in a folder |
| `file_document` | Ends the task with a folder and a filename |

The first time the model wants to file into a folder that it has not seen, or into one with sub-folders, it gets the content of that folder instead and has to confirm or choose again. The search reads the first pages of every file in the archive. The text stays in memory and is never written to disk, so the first document after a start takes longer. Scans without a text layer are only found by their name.

None of the tools changes anything on disk, and the model cannot create folders. After `max_agent_turns` turns (default: 15), or when it keeps repeating itself, it has to decide. If it still names no valid folder, the document is logged as an error and stays where it is. The dashboard shows every step, including the file names and excerpts the model saw.

## Giving the LLM more context

For each listed folder, the LLM sees its name. Two optional mechanisms provide richer context:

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
