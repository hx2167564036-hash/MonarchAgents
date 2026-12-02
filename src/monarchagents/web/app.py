"""FastAPI application skeleton for MonarchAgents (M0)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .. import DEFAULT_BUDGET_LIMIT, DEFAULT_REJECTION_THRESHOLD, __version__
from ..core import CourtEngine
from ..core.messages import msg
from ..locales import DEFAULT_LANGUAGE, LOCALES, get_locale
from ..storage import DEFAULT_DB_PATH, get_connection, init_db
from ..themes import DEFAULT_THEME, THEMES, get_theme, list_themes
from ..tools import MCPClient, register_mcp_tools

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ThemeUpdateRequest(BaseModel):
    theme_id: str


class LanguageUpdateRequest(BaseModel):
    language_id: str


class AgentCreateRequest(BaseModel):
    name: str
    adapter_type: str  # 'cli' | 'api'
    config: dict[str, Any] = {}
    notes: str = ""


class AgentTestRequest(BaseModel):
    adapter_type: str  # 'cli' | 'api'
    config: dict[str, Any] = {}
    agent_id: str | None = None  # test a saved agent (its stored key is used)


def _public_agent(agent: dict[str, Any]) -> dict[str, Any]:
    """Agent record for API responses: never leak the stored API key.

    The key stays in the local database (the engine reads it from there);
    HTTP responses only say whether one is configured.
    """
    out = dict(agent)
    cfg = dict(out.get("config") or {})
    cfg["api_key_set"] = bool(cfg.pop("api_key", None))
    out["config"] = cfg
    return out


class PositionCreateRequest(BaseModel):
    title_key: str
    scope: str
    reports_to: str = "cabinet"
    agent_id: str | None = None
    tools: list[str] = []
    budget_limit: float | None = None
    reason: str = "Appointed by monarch"


class DismissRequest(BaseModel):
    reason: str = "Dismissed by monarch"
    new_position_id: str | None = None


class EdictCreateRequest(BaseModel):
    edict: str
    rejection_threshold: int = DEFAULT_REJECTION_THRESHOLD
    budget_limit: float | None = None


class ConfirmChecklistRequest(BaseModel):
    items: list[dict[str, Any]] | None = None
    user_notes: str = ""
    background: bool = True


class ResolveEscalationRequest(BaseModel):
    decision: str  # continue | adjust_plan | accept_as_is
    notes: str = ""


class SettingsUpdateRequest(BaseModel):
    rejection_threshold: int | None = None
    budget_limit: float | None = None
    clear_budget_limit: bool = False
    onboarded: bool | None = None


class SkillInstallRequest(BaseModel):
    repo_url: str


class SkillToggleRequest(BaseModel):
    enabled: bool


class MCPConnectRequest(BaseModel):
    name: str
    command: str
    args: list[str] = []


def _load_settings(settings_path: Path) -> dict[str, Any]:
    if not settings_path.exists():
        return {
            "theme_id": DEFAULT_THEME,
            "language_id": DEFAULT_LANGUAGE,
            "rejection_threshold": DEFAULT_REJECTION_THRESHOLD,
            "budget_limit": DEFAULT_BUDGET_LIMIT,
            "onboarded": False,
        }
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("onboarded", False)
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {
        "theme_id": DEFAULT_THEME,
        "language_id": DEFAULT_LANGUAGE,
        "rejection_threshold": DEFAULT_REJECTION_THRESHOLD,
        "budget_limit": DEFAULT_BUDGET_LIMIT,
        "onboarded": False,
    }


def _save_settings(settings_path: Path, settings: dict[str, Any]) -> None:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _short_error(exc: Exception, limit: int = 300) -> str:
    """A one-line, capped error for API responses: type + first useful line."""
    text = str(exc)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    pick = lines[0] if lines else ""
    if len(lines) > 1:
        pick = next(
            (ln for ln in lines if "error" in ln.lower() or "failed" in ln.lower()),
            pick,
        )
    out = f"{type(exc).__name__}: {pick}" if pick else type(exc).__name__
    return out if len(out) <= limit else out[: limit - 1] + "…"


def _sweep_interrupted_tasks(engine: Any) -> None:
    """Clean up work a previous process left mid-flight when it closed.

    Execution runs inside this process, so after a restart any task still in
    an in-flight state belongs to a dead session and would otherwise sit in
    the task hall forever, looking alive. A task that never got its checklist
    was never accepted: delete it. A task interrupted mid-execution goes to
    escalation so the user decides what happens to it.
    """
    repo = engine.repo
    for task in repo.list_tasks():
        status = task["status"]
        if status == "clarifying" and not repo.get_checklist(task["id"]):
            repo.delete_task(task["id"])
        elif status in ("dispatched", "in_progress"):
            for sub in repo.list_tasks(parent_id=task["id"]):
                if sub["status"] in ("dispatched", "in_progress"):
                    repo.update_task(sub["id"], status="escalation_needed")
            repo.update_task(task["id"], status="escalation_needed")
            repo.log_message(
                task["id"],
                from_role="cabinet",
                to_role="monarch",
                channel="cabinet",
                content=engine._t("sweep_interrupted"),
            )


def create_app(
    db_path: Path | str = DEFAULT_DB_PATH,
    adapter_factory: Any | None = None,
) -> FastAPI:
    """Create the MonarchAgents FastAPI app and initialize SQLite."""
    resolved_db = init_db(db_path)
    settings_path = resolved_db.parent / "monarch_settings.json"

    def _lang() -> str:
        return str(_load_settings(settings_path).get("language_id") or "zh")

    engine = CourtEngine(resolved_db, adapter_factory=adapter_factory, language=_lang)
    _sweep_interrupted_tasks(engine)

    app = FastAPI(title="MonarchAgents", version=__version__)
    app.state.db_path = resolved_db
    app.state.settings_path = settings_path
    app.state.engine = engine

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.exists():
            raise HTTPException(status_code=404, detail="UI not found")
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/assets/{filename}")
    def serve_asset(filename: str) -> FileResponse:
        asset_path = (STATIC_DIR / "assets" / filename).resolve()
        assets_root = (STATIC_DIR / "assets").resolve()
        if not str(asset_path).startswith(str(assets_root)) or not asset_path.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(asset_path)

    @app.get("/api/themes")
    def api_themes() -> dict[str, Any]:
        settings = _load_settings(settings_path)
        active = get_theme(settings.get("theme_id"))
        return {"active_theme": active["id"], "themes": list_themes()}

    @app.get("/api/locales")
    def api_locales() -> dict[str, Any]:
        settings = _load_settings(settings_path)
        active = get_locale(settings.get("language_id"))
        return {"active_language": active["id"], "languages": list(LOCALES.values())}

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return _load_settings(settings_path)

    @app.post("/api/settings")
    def api_update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        settings = _load_settings(settings_path)
        if req.rejection_threshold is not None and req.rejection_threshold >= 1:
            settings["rejection_threshold"] = req.rejection_threshold
        if req.clear_budget_limit:
            settings["budget_limit"] = None
        elif req.budget_limit is not None:
            settings["budget_limit"] = req.budget_limit
        if req.onboarded is not None:
            settings["onboarded"] = req.onboarded
        _save_settings(settings_path, settings)
        return settings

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

    @app.post("/api/settings/language")
    def api_set_language(req: LanguageUpdateRequest) -> dict[str, Any]:
        if req.language_id not in LOCALES:
            raise HTTPException(
                status_code=400, detail=f"Unknown language_id: {req.language_id!r}"
            )
        settings = _load_settings(settings_path)
        settings["language_id"] = req.language_id
        _save_settings(settings_path, settings)
        return {"language_id": req.language_id, "language": get_locale(req.language_id)}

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

    # --- M1: Agents, Positions, Tasks, Checklist, Acceptance ----------------
    @app.get("/api/agents")
    def api_list_agents() -> dict[str, Any]:
        return {"agents": [_public_agent(a) for a in engine.repo.list_agents()]}

    @app.post("/api/agents", status_code=201)
    def api_create_agent(req: AgentCreateRequest) -> dict[str, Any]:
        return _public_agent(
            engine.repo.register_agent(
                name=req.name,
                adapter_type=req.adapter_type,
                config=req.config,
                notes=req.notes,
            )
        )

    @app.delete("/api/agents/{agent_id}")
    def api_delete_agent(agent_id: str) -> dict[str, Any]:
        agent = engine.repo.get_agent(agent_id)
        if not agent:
            raise HTTPException(
                status_code=404,
                detail=msg(_lang(), "agent_not_found", agent_id=agent_id),
            )
        appointed = [
            p
            for p in engine.repo.list_positions(status="active")
            if p.get("agent_id") == agent_id
        ]
        if appointed:
            raise HTTPException(status_code=400, detail=msg(_lang(), "agent_appointed"))
        engine.repo.delete_agent(agent_id)
        return {"ok": True}

    @app.post("/api/agents/test")
    def api_test_agent(req: AgentTestRequest) -> dict[str, Any]:
        """Verify an agent connection before (or after) registering it.

        Both kinds get one minimal REAL call: an installed-but-logged-out
        CLI is not a working connection, so presence alone proves nothing.
        Failures come back as ok=false with a readable message, never a 500.
        """
        adapter_type = req.adapter_type
        config: dict[str, Any] = {}
        if req.agent_id:
            saved = engine.repo.get_agent(req.agent_id)
            if not saved:
                raise HTTPException(
                    status_code=404,
                    detail=msg(_lang(), "agent_not_found", agent_id=req.agent_id),
                )
            adapter_type = saved["adapter_type"]
            config.update(saved.get("config") or {})
        config.update({k: v for k, v in req.config.items() if v not in (None, "")})

        if adapter_type == "cli":
            from ..adapters.cli import detect_clis

            kind = str(config.get("cli_kind") or "claude_code")
            if not config.get("binary"):
                hit = next((c for c in detect_clis() if c["kind"] == kind), None)
                if not (hit and hit["found"]):
                    return {
                        "ok": False,
                        "message": msg(_lang(), "test_cli_not_found", kind=kind),
                        "model": None,
                    }
            probe = {"id": "connection-test", "adapter_type": "cli", "config": config}
            try:
                adapter = engine.build_adapter(probe)
                res = adapter.dispatch("Reply with the single word: ok", timeout=60)
            except Exception as exc:  # noqa: BLE001 - surfaced readably
                return {"ok": False, "message": _short_error(exc), "model": None}
            return {
                "ok": True,
                "message": msg(_lang(), "test_connected_cli", kind=kind, seconds=res.seconds),
                "model": res.model,
            }

        probe = {"id": "connection-test", "adapter_type": "api", "config": config}
        try:
            adapter = engine.build_adapter(probe)
            res = adapter.dispatch("Reply with the single word: ok")
        except Exception as exc:  # noqa: BLE001 - surfaced readably
            return {"ok": False, "message": _short_error(exc), "model": None}
        return {
            "ok": True,
            "message": msg(_lang(), "test_connected_api", seconds=res.seconds),
            "model": res.model,
        }

    @app.get("/api/positions")
    def api_list_positions() -> dict[str, Any]:
        return {"positions": engine.repo.list_positions()}

    @app.post("/api/positions", status_code=201)
    def api_create_position(req: PositionCreateRequest) -> dict[str, Any]:
        return engine.repo.appoint_position(
            title_key=req.title_key,
            scope=req.scope,
            reports_to=req.reports_to,
            agent_id=req.agent_id,
            tools=req.tools,
            budget_limit=req.budget_limit,
            reason=req.reason,
        )

    @app.post("/api/positions/{position_id}/dismiss")
    def api_dismiss_position(position_id: str, req: DismissRequest) -> dict[str, Any]:
        try:
            return engine.dismiss_and_reassign(
                position_id, reason=req.reason, new_position_id=req.new_position_id
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/tasks")
    def api_list_tasks() -> dict[str, Any]:
        tasks = [t for t in engine.repo.list_tasks() if t["status"] != "voided"]
        return {"tasks": tasks}

    @app.get("/api/memorials")
    def api_list_all_memorials() -> dict[str, Any]:
        with get_connection(resolved_db) as conn:
            rows = conn.execute(
                "SELECT * FROM memorials ORDER BY created_at DESC"
            ).fetchall()
        return {"memorials": [dict(r) for r in rows]}

    @app.post("/api/tasks", status_code=201)
    def api_submit_edict(req: EdictCreateRequest) -> dict[str, Any]:
        try:
            return engine.submit_edict(
                req.edict,
                rejection_threshold=req.rejection_threshold,
                budget_limit=req.budget_limit,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            # e.g. a missing API key in the LLM factory: a configuration
            # problem the user can fix, not a server error.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - provider SDK errors land here
            # e.g. an invalid API key rejected by the provider (401): also a
            # configuration problem the user can fix, never a bare 500.
            raise HTTPException(status_code=400, detail=_short_error(exc)) from exc

    @app.get("/api/tasks/{task_id}")
    def api_get_task(task_id: str) -> dict[str, Any]:
        task = engine.repo.get_task(task_id)
        if not task:
            raise HTTPException(
                status_code=404, detail=msg(_lang(), "task_not_found", task_id=task_id)
            )
        subtasks = engine.repo.list_tasks(parent_id=task_id)
        memorials = list(engine.repo.list_memorials(task_id))
        for sub in subtasks:
            memorials.extend(engine.repo.list_memorials(sub["id"]))
        return {
            "task": task,
            "checklist": engine.repo.get_checklist(task_id),
            "subtasks": subtasks,
            "memorials": memorials,
            "messages": engine.repo.list_messages(task_id),
            "costs": engine.repo.list_costs(task_id),
        }

    @app.post("/api/tasks/{task_id}/void")
    def api_void_task(task_id: str) -> dict[str, Any]:
        if not engine.repo.get_task(task_id):
            raise HTTPException(
                status_code=404, detail=msg(_lang(), "task_not_found", task_id=task_id)
            )
        try:
            return {"task": engine.void_task(task_id)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/confirm")
    def api_confirm_task(
        task_id: str, req: ConfirmChecklistRequest
    ) -> dict[str, Any]:
        task = engine.repo.get_task(task_id)
        if not task:
            raise HTTPException(
                status_code=404, detail=msg(_lang(), "task_not_found", task_id=task_id)
            )
        chk = engine.repo.get_checklist(task_id)
        if not chk:
            raise HTTPException(
                status_code=404, detail=f"Task {task_id!r} has no checklist to confirm."
            )
        if not req.background:
            try:
                return engine.confirm_and_dispatch(
                    task_id, confirmed_items=req.items, user_notes=req.user_notes
                )
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 - provider SDK errors
                raise HTTPException(status_code=400, detail=_short_error(exc)) from exc

        engine.repo.confirm_checklist(
            task_id, items=req.items, user_notes=req.user_notes
        )
        updated = engine.repo.update_task(task_id, status="dispatched")

        def _run_bg() -> None:
            try:
                engine.confirm_and_dispatch(
                    task_id, confirmed_items=req.items, user_notes=req.user_notes
                )
            except Exception as exc:
                engine.repo.log_message(
                    task_id,
                    from_role="cabinet",
                    to_role="monarch",
                    channel="cabinet",
                    content=f"Dispatch failed: {type(exc).__name__}: {exc}",
                )
                engine.repo.update_task(task_id, status="escalation_needed")

        threading.Thread(target=_run_bg, daemon=True).start()
        return {"task": updated, "background": True}

    @app.post("/api/tasks/{task_id}/resolve")
    def api_resolve_task(task_id: str, req: ResolveEscalationRequest) -> dict[str, Any]:
        try:
            return engine.resolve_escalation(task_id, req.decision, notes=req.notes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- M2: Tools, GitHub Skills, MCP --------------------------------------
    @app.get("/api/tools")
    def api_list_tools() -> dict[str, Any]:
        return {
            "tools": [
                {"name": t.name, "description": t.description, "source": t.source}
                for t in engine.registry.list_tools()
            ]
        }

    @app.get("/api/cli-detection")
    def api_cli_detection() -> dict[str, Any]:
        from ..adapters.cli import detect_clis

        return {"clis": detect_clis()}

    @app.get("/api/skills")
    def api_list_skills() -> dict[str, Any]:
        return {"skills": engine.skills.list_skills()}

    @app.post("/api/skills/install", status_code=201)
    def api_install_skill(req: SkillInstallRequest) -> dict[str, Any]:
        try:
            installed = engine.skills.install_from_github(req.repo_url)
            return {"installed": installed}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/skills/{name}/toggle")
    def api_toggle_skill(name: str, req: SkillToggleRequest) -> dict[str, Any]:
        try:
            return engine.skills.set_enabled(name, req.enabled)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/mcp/connect")
    def api_connect_mcp(req: MCPConnectRequest) -> dict[str, Any]:
        try:
            client = MCPClient(command=req.command, args=req.args)
            registered = register_mcp_tools(req.name, client, engine.registry)
            return {"server": req.name, "registered_tools": registered}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
