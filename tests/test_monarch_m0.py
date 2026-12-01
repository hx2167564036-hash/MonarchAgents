"""M0 skeleton tests for MonarchAgents."""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from monarchagents import DEFAULT_BUDGET_LIMIT, DEFAULT_REJECTION_THRESHOLD, NEUTRAL_ROLES
from monarchagents.adapters import BUILTIN_PROVIDERS, SUPPORTED_CLI_ADAPTERS
from monarchagents.locales import (
    DEFAULT_LANGUAGE,
    LOCALE_TERM_KEYS,
    LOCALES,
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
        # Descriptive copy is theme-specific too (each theme describes
        # its own monarch/cabinet in its own imagery).
        "monarch_desc", "cabinet_desc", "hero_subtitle", "roster_sub",
        "empty_overview", "feed_empty",
        # Seals and stamps follow the language too (the theme keeps its
        # shape and colours; only the wording changes).
        "seal_monarch", "seal_cabinet", "seal_minister", "edict_stamp",
    }
    assert set(THEME_TERM_KEYS) == {
        "seal_monarch", "seal_cabinet", "seal_minister", "edict_stamp",
    }
    # The 22 locale keys are disjoint from the theme terms; the 4 seal
    # keys live in both (theme terms hold the theme's own-language value,
    # translations override it per language).
    locale_moved = moved - set(THEME_TERM_KEYS)
    assert locale_moved <= set(LOCALE_TERM_KEYS)
    assert locale_moved.isdisjoint(set(THEME_TERM_KEYS))
    assert set(THEME_TERM_KEYS) <= moved
    # Only the seals/stamps stay in the theme's own language.
    for tid, theme in THEMES.items():
        assert set(theme["terms"].keys()) == set(THEME_TERM_KEYS), tid
    # Every translations map only holds moved keys, with non-empty values.
    from monarchagents.locales import LOCALES
    all_langs = set(LOCALES)
    for tid, theme in THEMES.items():
        tr = theme.get("translations", {})
        assert set(tr) <= all_langs, tid
        for lang, vals in tr.items():
            assert set(vals) <= moved, (tid, lang)
            assert all(isinstance(v, str) and v for v in vals.values())

    def resolved(tid, lang, key):
        t = get_theme(tid)
        v = t.get("translations", {}).get(lang, {}).get(key)
        return v if v is not None else LOCALES[lang]["terms"][key]

    # zh_court: 9 languages (zh is its own generic pack, so no zh map).
    # en holds the 6 descriptions + 4 seals; the other 8 hold the 5 keys
    # that differ from the (ermine-flavoured) generic packs + 4 seals.
    zh_tr = get_theme("zh_court").get("translations", {})
    assert set(zh_tr) == all_langs - {"zh"}
    assert set(zh_tr["en"]) == {
        "monarch_desc", "cabinet_desc", "hero_subtitle", "roster_sub",
        "empty_overview", "feed_empty",
        "seal_monarch", "seal_cabinet", "seal_minister", "edict_stamp",
    }
    for lang in ("ja", "ko", "fr", "de", "es", "pt", "ru", "ar"):
        assert set(zh_tr[lang]) == {
            "monarch", "app_tagline", "monarch_desc", "cabinet_desc",
            "hero_subtitle",
            "seal_monarch", "seal_cabinet", "seal_minister", "edict_stamp",
        }, lang
    assert "dragon robe" in zh_tr["en"]["monarch_desc"]
    # The three themes describe the monarch differently in every language.
    for lang in all_langs - {"zh"}:
        descs = {resolved(t, lang, "monarch_desc")
                 for t in ("zh_court", "en_royal", "parliament")}
        assert len(descs) == 3, lang
    # parliament and en_royal translate their names in every language;
    # the zh/en maps hold all 22 locale keys (plus the seals that differ
    # from the theme's own-language terms), the other 8 hold only the
    # keys that differ from the generic packs.
    for tid in ("parliament", "en_royal"):
        tr = get_theme(tid).get("translations", {})
        assert set(tr) == all_langs, tid
        for lang in ("zh", "en"):
            assert set(tr[lang]) - set(THEME_TERM_KEYS) == locale_moved, f"{tid}.{lang}"
    # Seals follow the language: the cabinet seal no longer stays Chinese.
    assert get_theme("zh_court")["translations"]["en"]["seal_cabinet"] == "CABINET\nSEAL"
    assert get_theme("parliament")["translations"]["en"]["seal_cabinet"] == "CABINET"
    assert get_theme("en_royal")["translations"]["zh"]["seal_cabinet"] == "枢密\n之印"
    assert get_theme("parliament")["translations"]["zh"]["edict_stamp"] == "议事文件"
    assert get_theme("en_royal")["terms"]["seal_cabinet"] == "PRIVY\nSEAL"
    # Every square seal fits its 52px box (longest line <= 8 code points;
    # longer words render at 10px via .seal-sm); the stamp is inline text.
    def _longest(v):
        return max(len(list(part)) for part in v.split("\n"))
    for tid, theme in THEMES.items():
        for k in ("seal_monarch", "seal_cabinet", "seal_minister"):
            assert _longest(theme["terms"][k]) <= 8, f"{tid}.{k}"
        assert theme["terms"]["edict_stamp"]
        for lang, terms in theme.get("translations", {}).items():
            for k, v in terms.items():
                if k in ("seal_monarch", "seal_cabinet", "seal_minister"):
                    assert _longest(v) <= 8, f"{tid}.{lang}.{k}"
    # Spot checks for the 8 new languages.
    assert get_theme("parliament")["translations"]["ja"]["monarch"] == "首相"
    assert get_theme("parliament")["translations"]["ar"]["monarch"] == "رئيس الوزراء"
    assert get_theme("en_royal")["translations"]["ja"]["monarch"] == "国王"
    assert get_theme("en_royal")["translations"]["ru"]["monarch"] == "Король"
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


def test_role_names_use_placeholders_in_zh_en():
    # Role titles inside generic sentences must be placeholders so they
    # follow the theme (parliament's cabinet is not 内阁大臣 / Chief Minister).
    zh = LOCALES["zh"]["terms"]
    for key in (
        "edict_helper", "roster_hint", "conn_cabinet", "conn_dispatch",
        "step_5_sub", "step_note", "checklist_title", "onboard_s2",
        "onboard_s3", "toast_dispatched", "loading_dispatch",
    ):
        v = zh[key]
        assert "内阁大臣" not in v and "臣子" not in v and "陛下" not in v, f"zh.{key}"
        assert "{" in v and "}" in v, f"zh.{key} has no placeholder"
    en = LOCALES["en"]["terms"]
    for key in (
        "edict_helper", "roster_hint", "conn_dispatch", "step_1_sub",
        "step_5_sub", "onboard_s2", "onboard_s3", "toast_dispatched",
        "loading_dispatch",
    ):
        v = en[key]
        assert "Chief Minister" not in v, f"en.{key}"
        assert "courtier" not in v.lower(), f"en.{key}"
        assert "{" in v and "}" in v, f"en.{key} has no placeholder"
    assert "{cabinet}" in zh["onboard_s2"] and "{minister}" in zh["onboard_s3"]
    assert "{cabinet}" in en["onboard_s2"] and "{minister}" in en["onboard_s3"]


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
    assert set(by_id["zh_court"]["translations"]) == {
        "en", "ja", "ko", "fr", "de", "es", "pt", "ru", "ar",
    }
    assert "dragon robe" in by_id["zh_court"]["translations"]["en"]["monarch_desc"]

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


def test_brand_logo_is_one_static_crown_mark(tmp_path):
    app = create_app(db_path=tmp_path / "monarch.sqlite")
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    html = home.text
    # One unified logo for the app: a crown SVG in the sidebar badge,
    # not a per-theme character/emoji (君/👑/portcullis) swapped by JS.
    assert 'class="seal brand-logo" id="brand-seal"' in html
    assert 'viewBox="0 0 48 48"' in html
    assert "brand_mark" not in html
    assert "PORTCULLIS_SVG" not in html
    # No theme carries a brand mark any more.
    assert all("brand_mark" not in t.get("assets", {}) for t in THEMES.values())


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

    # First-run onboarding flag defaults to False and persists via /api/settings
    st = client.get("/api/settings").json()
    assert st["onboarded"] is False
    upd = client.post("/api/settings", json={"onboarded": True}).json()
    assert upd["onboarded"] is True
