# Project rules for Claude Code

Portfolio prototype: AI incident triage and root-cause copilot. Read PLAN.md first and work one phase at a time.

## Hard rules
- Synthetic data only. Never add real ticket text, hostnames, group names, tool names or screenshots from any employer. Do not commit any .xlsx.
- Generic naming only. Banned tokens in data and code are checked by tests/test_data.py against data/local/banned_tokens.txt (never committed).
- Every number shown in the app or README must come from code or a visible assumption. Never invent metrics.
- Evaluate on held-out wordings (`itc.splits.split_by_wording`), never a random row split.
- The app must run with no API key. LLM output is cached to data/cache and committed only if non-sensitive.
- Describe the project as a personal prototype on synthetic data, never as production.

## Conventions
- Python 3.11, src layout, ruff (line length 100), pytest. Deterministic seeds.
- Run `ruff check . && pytest -q` before finishing a phase; stop at each phase's "done when".
