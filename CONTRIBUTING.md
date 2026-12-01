# Contributing to MonarchAgents

Thank you for your interest in contributing to **MonarchAgents**!

## Development Setup

```bash
git clone https://github.com/hx2167564036-hash/research-crew.git
cd research-crew
git checkout monarch
uv sync --extra dev
```

Run tests and lint before opening a PR:

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check src tests
```

## Ways to Contribute

1. **Add a Cultural Theme**:
   - Create a single file under `src/monarchagents/themes/<your_theme>.py` defining `THEME` (`id`, `name`, `terms`, `css_vars`).
   - Register it in `src/monarchagents/themes/__init__.py`.
   - Ensure all neutral keys match `THEME_TERM_KEYS` (verified by `tests/test_monarch_m0.py`).
2. **Add a CLI Adapter**:
   - Implement `BaseAdapter.dispatch` in `src/monarchagents/adapters/cli.py` with structured output parsing and mock tests.
3. **Share a Skill**:
   - Any GitHub repository with a `SKILL.md` (YAML `name` + `description` frontmatter) can be installed directly in the Skills view.

## Rules

- Keep internal logic neutral (`monarch`, `cabinet`, `minister`, `memorial`, `appointments`); never hardcode theme terminology in backend logic.
- Token counts must come strictly from provider metadata — never estimate or fabricate usage.
- Never commit `.env`, API keys, or local `runs/` databases.
