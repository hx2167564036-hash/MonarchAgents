"""FastAPI application skeleton for MonarchAgents (M0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .. import DEFAULT_BUDGET_LIMIT, DEFAULT_REJECTION_THRESHOLD
from ..storage import DEFAULT_DB_PATH, get_connection, init_db
from ..themes import DEFAULT_THEME, THEMES, get_theme, list_themes

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ThemeUpdateRequest(BaseModel):
    theme_id: str


def _load_settings(settings_path: Path) -> dict[str, Any]:
    if not settings_path.exists():
        return {
            "theme_id": DEFAULT_THEME,
            "rejection_threshold": DEFAULT_REJECTION_THRESHOLD,
            "budget_limit": DEFAULT_BUDGET_LIMIT,
        }
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {
        "theme_id": DEFAULT_THEME,
        "rejection_threshold": DEFAULT_REJECTION_THRESHOLD,
        "budget_limit": DEFAULT_BUDGET_LIMIT,
    }


def _save_settings(settings_path: Path, settings: dict[str, Any]) -> None:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def create_app(db_path: Path | str = DEFAULT_DB_PATH) -> FastAPI:
    """Create the MonarchAgents FastAPI app and initialize SQLite."""
    resolved_db = init_db(db_path)
    settings_path = resolved_db.parent / "monarch_settings.json"

    app = FastAPI(title="MonarchAgents", version="0.1.0a0")
    app.state.db_path = resolved_db
    app.state.settings_path = settings_path

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.exists():
            raise HTTPException(status_code=404, detail="UI not found")
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/api/themes")
    def api_themes() -> dict[str, Any]:
        settings = _load_settings(settings_path)
        active = get_theme(settings.get("theme_id"))
        return {"active_theme": active["id"], "themes": list_themes()}

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return _load_settings(settings_path)

    @app.post("/api/settings/theme")
    def api_set_theme(req: ThemeUpdateRequest) -> dict[str, Any]:
        if req.theme_id not in THEMES:
            raise HTTPException(
                status_code=400, detail=f"Unknown theme_id: {req.theme_id!r}"
            )
        settings = _load_settings(settings_path)
        settings["theme_id"] = req.theme_id
        _save_settings(settings_path, settings)
        return {"theme_id": req.theme_id, "theme": get_theme(req.theme_id)}

    @app.get("/api/overview")
    def api_overview() -> dict[str, Any]:
        with get_connection(resolved_db) as conn:
            agents = [
                dict(r)
                for r in conn.execute("SELECT id, name, adapter_type, status FROM agents")
            ]
            positions = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, title_key, scope, reports_to, agent_id, status FROM positions"
                )
            ]
            tasks = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, edict, status, position_id, rejection_count FROM tasks"
                )
            ]
        return {
            "hierarchy": {
                "monarch": {"role": "monarch"},
                "cabinet": [p for p in positions if p.get("title_key") == "cabinet"],
                "minister": [p for p in positions if p.get("title_key") != "cabinet"],
            },
            "counts": {
                "agents": len(agents),
                "positions": len(positions),
                "tasks": len(tasks),
            },
            "positions": positions,
            "tasks": tasks,
        }

    return app
