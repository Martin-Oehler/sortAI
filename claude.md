## Command line use
- Always use bash unless otherwise instructed

## Documentation
- Always read the README.md first to get a clear understanding of the project
- Make sure to update the README.md accordingly after making code changes (only if it needs updating)

## Testing
- You are an autonomous coding agent. Perform tests and fully verify all your work by yourself before coming back to me
- Give me proof of your testing and results
- Run the automated tests after every change
- Additionally, verify your work end to end with the `verify` skill (`.claude/skills/verify/SKILL.md`). It runs the sortai cli and the dashboard in a throwaway sandbox
- The user's documents are private. Nothing from real documents may reach a session: no content, file names, folder names, logs or detailed results. Build and debug with made-up documents
- To measure sorting quality on real documents, run only `sortai benchmark run`, `score` and `compare` (see README). They print nothing but scores. Never open the benchmark folder, never inspect single failures, and never change the code so that a run prints or saves more
- A production sortAI may be running from this checkout. Apart from those benchmark commands, never run `sortai` without a sandbox: the default config is the production config, and `tests/config/config.toml` shares `logs/` with production
- You have a browser integration available to access the dashboard (access to the tool needs to be requested from me)
- Clean up after yourself: Undo any changes you did to the tests folder, and stop only the processes that you started