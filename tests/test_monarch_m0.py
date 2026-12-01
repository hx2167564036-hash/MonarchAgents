"""M0 skeleton tests for MonarchAgents."""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from monarchagents import DEFAULT_BUDGET_LIMIT, DEFAULT_REJECTION_THRESHOLD, NEUTRAL_ROLES
from monarchagents.adapters import BUILTIN_PROVIDERS, SUPPORTED_CLI_ADAPTERS
from monarchagents.locales import (
    DEFAULT_LANGUAGE,
    LOCALES,
    LOCALE_TERM_KEYS,
    THEME_TERM_KEYS,
    get_locale,
)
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


def test_theme_translations_cover_moved_keys():
    import re

    moved = {
        "overview", "tasks", "checklist", "skills", "settings",
        "monarch", "cabinet", "minister", "memorial", "appointments",
        "court_roster", "feed_title", "onboard_title", "app_tagline",
        "hall_eyebrow", "monarch_address",
    }
    assert set(THEME_TERM_KEYS) == {
        "seal_monarch", "seal_cabinet", "seal_minister", "edict_stamp",
    }
    assert moved <= set(LOCALE_TERM_KEYS)
    assert moved.isdisjoint(set(THEME_TERM_KEYS))
    # Only the seals/stamps stay in the theme's own language.
    for tid, theme in THEMES.items():
        assert set(theme["terms"].keys()) == set(THEME_TERM_KEYS), tid
    # zh_court needs no translations: the generic packs are its own words.
    assert get_theme("zh_court").get("translations", {}) == {}
    # parliament and en_royal translate their names per language.
    for tid, langs in (("parliament", ("zh", "en")), ("en_royal", ("en", "zh"))):
        tr = get_theme(tid).get("translations", {})
        assert set(tr) == set(langs), tid
        for lang, terms in tr.items():
            assert set(terms) == moved, f"{tid}.{lang}"
            assert all(isinstance(v, str) and v for v in terms.values())
    # Theme-specific names differ from the generic packs.
    assert get_theme("parliament")["translations"]["zh"]["monarch"] == "首相"
    assert get_theme("parliament")["translations"]["en"]["monarch"] == "Prime Minister"
    assert get_theme("en_royal")["translations"]["zh"]["monarch"] == "国王"
    assert get_theme("en_royal")["translations"]["en"]["cabinet"] == "Chief Minister"
    # Placeholders inside translation values must resolve.
    allowed = set(THEME_TERM_KEYS) | set(LOCALE_TERM_KEYS) | {"n", "status", "thr"}
    for tid, theme in THEMES.items():
        for lang, terms in theme.get("translations", {}).items():
            for key, value in terms.items():
                for ph in re.findall(r"\{([a-z_]+)\}", value):
                    assert ph in allowed, f"{tid}.{lang}.{key}: unknown {{{ph}}}"


def test_theme_names_cover_all_languages():
    # Theme names follow the selected language, like everything else.
    from monarchagents.locales import LOCALES

    for tid, theme in THEMES.items():
        assert set(theme["names"]) == set(LOCALES), tid
        assert all(isinstance(v, str) and v for v in theme["names"].values())
    assert THEMES["zh_court"]["names"]["en"] == "Chinese Imperial Court"
    assert THEMES["parliament"]["names"]["en"] == "Parliamentary Cabinet"
    assert THEMES["parliament"]["names"]["zh"] == "议会内阁"
    assert THEMES["en_royal"]["names"]["zh"] == "西方王廷"


def test_status_keys_cover_all_badge_values():
    # Statuses rendered by the frontend must have a translation in every
    # language (backend sends English enum values, never shown raw).
    for sid in (
        "drafted", "clarifying", "awaiting_confirmation", "dispatched",
        "in_progress", "awaiting_acceptance", "presented", "rejected",
        "escalation_needed", "active", "dismissed", "pending", "approved",
        "idle", "running", "suspended",
    ):
        assert f"status_{sid}" in LOCALE_TERM_KEYS, sid
        for lid, locale in LOCALES.items():
            assert locale["terms"][f"status_{sid}"], f"{lid}.status_{sid}"


def test_locales_share_identical_keys_and_split():
    # 10 mainstream languages, identical generic-UI key sets.
    assert set(LOCALES) == {
        "zh", "en", "ja", "ko", "fr", "de", "es", "pt", "ru", "ar",
    }
    assert DEFAULT_LANGUAGE == "zh"
    base_keys = set(get_locale("zh")["terms"].keys())
    assert base_keys == set(LOCALE_TERM_KEYS)
    for lid, locale in LOCALES.items():
        assert set(locale["terms"].keys()) == base_keys, f"Key mismatch in {lid}"
        assert locale["name"] and locale["native_name"]
        assert isinstance(locale["rtl"], bool)
    assert [lid for lid, loc in LOCALES.items() if loc["rtl"]] == ["ar"]
    # Theme-owned terms (专用语) and locale terms are disjoint by construction.
    assert set(THEME_TERM_KEYS).isdisjoint(set(LOCALE_TERM_KEYS))
    assert set(get_theme("zh_court")["terms"].keys()) == set(THEME_TERM_KEYS)


def test_locale_placeholders_only_reference_known_keys():
    import re

    allowed = (
        set(THEME_TERM_KEYS) | set(LOCALE_TERM_KEYS) | {"n", "status", "thr"}
    )
    for lid, locale in LOCALES.items():
        for key, value in locale["terms"].items():
            for ph in re.findall(r"\{([a-z_]+)\}", value):
                assert ph in allowed, f"{lid}.{key}: unknown {{{ph}}}"


def test_web_locale_switching(tmp_path):
    app = create_app(db_path=tmp_path / "monarch.sqlite")
    client = TestClient(app)

    locales = client.get("/api/locales")
    assert locales.status_code == 200
    payload = locales.json()
    assert payload["active_language"] == "zh"
    assert {lang["id"] for lang in payload["languages"]} == set(LOCALES)
    assert all("terms" in lang for lang in payload["languages"])
    ja = next(lang for lang in payload["languages"] if lang["id"] == "ja")
    assert ja["terms"]["issue_edict"] == "勅令を出す"

    themes = client.get("/api/themes")
    assert len(themes.json()["themes"][0]["terms"]) == len(THEME_TERM_KEYS)
    by_id = {t["id"]: t for t in themes.json()["themes"]}
    assert by_id["parliament"]["translations"]["en"]["monarch"] == "Prime Minister"
    assert by_id["parliament"]["translations"]["zh"]["monarch"] == "首相"
    assert by_id["zh_court"]["translations"] == {}

    switched = client.post("/api/settings/language", json={"language_id": "ja"})
    assert switched.status_code == 200
    assert switched.json()["language_id"] == "ja"
    settings = client.get("/api/settings").json()
    assert settings["language_id"] == "ja"

    bad = client.post("/api/settings/language", json={"language_id": "xx"})
    assert bad.status_code == 400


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
