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
- A production sortAI may be running from this checkout. Never run `sortai` without a sandbox: the default config is the production config, and `tests/config/config.toml` shares `logs/` with production
- You have a browser integration available to access the dashboard (access to the tool needs to be requested from me)
- Clean up after yourself: Undo any changes you did to the tests folder, and stop only the processes that you started