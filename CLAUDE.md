# CLAUDE.md: rag-research-assistant

Owner and sole author: Ahmed Idowu Agbelejoye (github.com/Agbelejoye). This repo is a portfolio project for data science and AI internships.

## How to work
- Follow ROADMAP.md milestone by milestone. Before each milestone, state the plan in 3 to 6 lines, then build.
- Language: Python 3.11. Package and environment: uv (fall back to venv + pip if uv is missing).
- Code lives in `src/rag/`, tests in `tests/`. Type hints everywhere, small functions, docstrings on public functions.
- Every feature gets tests; run `ruff check .` and `pytest -q` before every commit. Never commit failing tests.
- Commits: small, Conventional Commits style (`feat:`, `fix:`, `test:`, `docs:`, `chore:`). After each milestone passes: in a cloud session (claude.ai/code), push the session branch and create a pull request titled with the milestone; in a local terminal session, push to `origin main`.
- Do not add "Co-Authored-By" or any AI attribution to commits or PRs.
- Secrets: read API keys only from environment variables (.env). Never print, log or commit keys. Never ask the user to paste keys into chat.
- Tests must not call paid APIs: use the Mock provider in tests.
- Keep README.md current: setup, how to run, results table with real measured numbers only. Never invent metrics.
- Tick finished items in ROADMAP.md in the same commit that completes them.
