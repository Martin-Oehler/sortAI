---
name: verify
description: Verify a sortAI change end to end (CLI, inbox watcher, dashboard, LLM pipeline) in a throwaway sandbox that cannot touch the production setup. Use after changing code, prompts, or the dashboard, and before calling the work done.
---

# Verify a sortAI change end to end

`sandbox.py` (next to this file) creates a temporary folder with its own config,
inbox, archive, staging, logs, queue, memory and port. It runs the code and
prompts of the checkout it is in. Use it for every `sortai` command.

## Protect production

A production sortAI may be running on this machine, from the main checkout:
a tray app that sorts real documents.

- Never run `sortai`, `python -m sortai` or `sortai-tray` directly. Without
  `--config` they use `config/config.toml`, which is production.
- Do not use `tests/config/config.toml` either. Its data folders are test
  fixtures, but its `logs/` holds the production log and review queue.
- Real documents are private: their content, file names and folder names must never
  reach you. Do not open production's logs, queue, inbox or archive, or LM Studio's logs.
- The only command you may run on real documents is `sortai benchmark run`, `score` or
  `compare`, because it prints nothing but scores. See "Benchmark" in the README. If a run
  fails or scores badly, reproduce the problem with made-up documents in a sandbox. Never
  look into the benchmark folder, and never change the code to print or save more.
- Never stop, restart or reinstall production. Stop only what you started, with
  `stop`. Do not kill processes by name.
- Never run `pip install` in the production `.venv`. If a change needs new
  dependencies, create a separate venv outside the repository and use its Python.
- Production reads `prompts/` and `src/sortai/static/` live and loads Python code
  at its next start. So an edit or a branch switch in the main checkout reaches
  production even without this skill. A separate worktree or clone avoids that.

## 1. Set up

Run from the root of the checkout that has your change, in Bash:

```bash
PY=/path/to/main/checkout/.venv/Scripts/python   # .venv/bin/python on Linux and macOS
SB=.claude/skills/verify/sandbox.py
```

A worktree or clone has no `.venv` of its own. Using the one in the main checkout
is fine, because the commands below put your checkout's `src` first.

## 2. Run the automated tests

```bash
PYTHONPATH="$PWD/src" $PY -m pytest tests/ -q
```

Without `PYTHONPATH`, a worktree or clone silently tests the main checkout's code.

## 3. Create the sandbox

```bash
$PY $SB create            # add --production PATH when working in a separate clone
B=C:/path/it/printed      # the "Sandbox:" line
```

`create` also records the state of production for the comparison in step 6.
Check that the printed `Code:` path is the checkout with your change.

| Option | Use it for |
|--------|------------|
| `--llm stub` (default) | Everything except LLM behaviour. Fixed answers, needs no LM Studio. |
| `--llm real` | Changes to prompts, the pipeline or the LLM client. Uses LM Studio on port 1234. |
| `--no-review` | Moving files straight into the archive instead of staging them. |

LM Studio is the one thing the sandbox shares with production. `--llm real` sends
requests with the production default model, so it can delay a document that
production is processing, but it changes no production data. Do not load or unload
models by hand. If you add or change an LLM stage, extend `stub_answer()` too.

## 4. Verify with the CLI

```bash
$PY $SB run $B ping
$PY $SB run $B tree
cp $B/samples/bank_statement.pdf $B/inbox/     # processing moves the file, so use a copy
$PY $SB run $B process $B/inbox/bank_statement.pdf --verbose
$PY $SB run $B log
```

Any `sortai` arguments work after the sandbox path, for example
`run $B --dry-run process ...` or `run $B watch --once`. For `validate`, write
the test set into `$B`. For `validate` and `benchmark`, first copy the samples into
folders of `$B/archive`. The benchmark's private folder is then `$B/benchmark`.

Expected with the stub, and what a good real run should come close to:

| Sample | Folder |
|--------|--------|
| `bank_letter.pdf` | `bank/letters` |
| `bank_statement.pdf` | `bank/statements` |
| `mobile_invoice.pdf` | `invoices` |

## 5. Verify the dashboard and the watcher

Start `serve` as a background task (it blocks until `stop`), then wait for it:

```bash
$PY $SB serve $B          # in the background; --no-watch or --tray if you need them
$PY $SB wait $B           # prints the URL
cp $B/samples/*.pdf $B/inbox/
```

The three samples should appear as pending. Go through the flow your change
touches, in the browser at the printed URL or with the API:

```bash
U=http://localhost:PORT
curl -s $U/api/queue                      # items with id, status, proposed_folder
curl -s -X POST $U/api/accept/ID          # file moves to $B/archive/<proposed_folder>
curl -s -X POST $U/api/reject/ID          # file moves to $B/rejected
curl -s -X POST $U/api/reprocess -H 'Content-Type: application/json' \
     -d '{"type":"queue","id":"ID","hint":"put it into invoices"}'
curl -s $U/api/memory                     # has a rule after accepting a reprocessed item
```

Reprocessing replaces the item, so read the queue again for its new id. For
changes to the page itself, use a browser and look at the result. "Reveal"
buttons open an Explorer window on the user's desktop, so leave them alone unless
they are what you changed. `--tray` shows a second tray icon for as long as it runs.

Check the files on disk as well as the responses:
`find $B/inbox $B/review $B/rejected $B/archive -name '*.pdf'`.

## 6. Clean up and check production

```bash
$PY $SB stop $B
$PY $SB check $B
$PY $SB destroy $B
```

`check` compares size and modification time of the production config, logs, queue,
inbox, staging, rejected and memory files with `create`, and whether the production
dashboard is still up. It names only the kind of file that changed, because file names
are private. Changed logs or waiting documents are expected if production sorted a real
document in the meantime, or the user reviewed one. Do not open the logs to find out.
Tell the user what changed, and do not try to repair it yourself.

## 7. Report

Say what you ran and show the evidence: the test summary, the relevant output or a
screenshot, where the files ended up, and the `check` result. Say which LLM option
you used and what you did not verify.
