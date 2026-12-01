"""M0 skeleton tests for MonarchAgents."""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from monarchagents import DEFAULT_BUDGET_LIMIT, DEFAULT_REJECTION_THRESHOLD, NEUTRAL_ROLES
from monarchagents.adapters import BUILTIN_PROVIDERS, SUPPORTED_CLI_ADAPTERS
from monarchagents.storage import TABLES, init_db
from monarchagents.themes import THEMES, get_theme
from monarchagents.web import create_app


def test_neutral_defaults_and_adapters():
    assert NEUTRAL_ROLES == ("monarch", "cabinet", "minister")
    assert DEFAULT_REJECTION_THRESHOLD == 3
    assert DEFAULT_BUDGET_LIMIT is None
    assert set(SUPPORTED_CLI_ADAPTERS) == {"claude_code", "codex", "gemini_cli"}
    assert "deepseek" in BUILTIN_PROVIDERS
    assert "anthropic" in BUILTIN_PROVIDERS


def test_themes_share_identical_neutral_keys():
    assert set(THEMES) == {"zh_court", "en_royal", "parliament"}
    base_keys = set(get_theme("zh_court")["terms"].keys())
    for tid, theme in THEMES.items():
        assert set(theme["terms"].keys()) == base_keys, f"Key mismatch in {tid}"
        assert theme["css_vars"]


def test_sqlite_init_creates_all_seven_tables(tmp_path):
    db_path = init_db(tmp_path / "monarch.sqlite")
    assert db_path.exists()
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    existing = {r[0] for r in rows}
    assert set(TABLES) <= existing


def test_web_skeleton_overview_and_theme_switching(tmp_path):
    app = create_app(db_path=tmp_path / "monarch.sqlite")
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "MonarchAgents" in home.text

    themes = client.get("/api/themes")
    assert themes.status_code == 200
    assert themes.json()["active_theme"] == "zh_court"

    switched = client.post("/api/settings/theme", json={"theme_id": "en_royal"})
    assert switched.status_code == 200
    assert switched.json()["theme_id"] == "en_royal"

    bad = client.post("/api/settings/theme", json={"theme_id": "nope"})
    assert bad.status_code == 400

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    data = overview.json()
    assert data["counts"] == {"agents": 0, "positions": 0, "tasks": 0}
    assert "monarch" in data["hierarchy"]
    assert "cabinet" in data["hierarchy"]
    assert "minister" in data["hierarchy"]
