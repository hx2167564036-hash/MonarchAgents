"""Local Web Dashboard for ResearchCrew.

Run with::

    python -m researchcrew.web
    researchcrew-web --port 8000

Provides a FastAPI backend with Server-Sent Events (SSE) for live run
progress, checkpoint inspection across both CLI and Web runs, one-click
resume from ``runs/<run-id>.sqlite``, and side-by-side run comparison.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

from .graph import build_graph
from .llm import BUILTIN_PROVIDERS, get_llm
from .main import ROLE_ORDER, _apply_config_to_env, apply_mode, load_config
from .modes import DEFAULT_MODE, MODE_NAMES, MODES

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _meta_path(runs_dir: Path, run_id: str) -> Path:
    return runs_dir / f"{run_id}.meta.json"


def _db_path(runs_dir: Path, run_id: str) -> Path:
    return runs_dir / f"{run_id}.sqlite"


def _read_meta(runs_dir: Path, run_id: str) -> dict[str, Any]:
    path = _meta_path(runs_dir, run_id)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_meta(runs_dir: Path, run_id: str, meta: dict[str, Any]) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = _meta_path(runs_dir, run_id)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _projects_path(runs_dir: Path) -> Path:
    return runs_dir / "projects.json"


def _load_projects(runs_dir: Path) -> list[dict[str, Any]]:
    path = _projects_path(runs_dir)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_projects(runs_dir: Path, projects: list[dict[str, Any]]) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    _projects_path(runs_dir).write_text(
        json.dumps(projects, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def get_project(runs_dir: Path, project_id: str) -> dict[str, Any] | None:
    for proj in _load_projects(runs_dir):
        if proj.get("id") == project_id:
            return proj
    return None


def _providers_path(runs_dir: Path) -> Path:
    return runs_dir / "providers.json"


def _load_saved_providers(runs_dir: Path) -> dict[str, Any]:
    path = _providers_path(runs_dir)
    if not path.exists():
        return {"custom_providers": {}, "models": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("custom_providers", {})
            data.setdefault("models", {})
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"custom_providers": {}, "models": {}}


def _save_saved_providers(runs_dir: Path, data: dict[str, Any]) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    _providers_path(runs_dir).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _upsert_env_var(env_path: Path, key: str, value: str) -> None:
    """Write or update ``key=value`` in ``.env`` and ``os.environ``."""
    os.environ[key] = value
    lines = (
        env_path.read_text(encoding="utf-8").splitlines()
        if env_path.exists()
        else []
    )
    prefix = f"{key}="
    replaced = False
    new_lines: list[str] = []
    for line in lines:
        if line.startswith(prefix):
            new_lines.append(f"{key}={value}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.append(f"{key}={value}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _merge_saved_providers(config: dict[str, Any], runs_dir: Path) -> None:
    saved = _load_saved_providers(runs_dir)
    if saved["custom_providers"]:
        cp = config.setdefault("custom_providers", {})
        if isinstance(cp, dict):
            cp.update(saved["custom_providers"])
    if saved["models"]:
        mp = config.setdefault("models", {})
        if isinstance(mp, dict):
            mp.update(saved["models"])


def summarize_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate usage records by (role, model) without estimating tokens."""
    if not records:
        return {"rows": [], "total_seconds": 0.0, "total_tokens": None}

    by_role_model: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (str(record.get("role", "")), str(record.get("model", "")))
        by_role_model.setdefault(key, []).append(record)

    ordered_keys = sorted(
        by_role_model,
        key=lambda k: (
            ROLE_ORDER.index(k[0]) if k[0] in ROLE_ORDER else len(ROLE_ORDER)
        ),
    )

    rows: list[dict[str, Any]] = []
    total_seconds = 0.0
    total_tokens = 0
    any_tokens = False

    for role, model in ordered_keys:
        group = by_role_model[(role, model)]
        seconds = round(sum(float(r.get("seconds") or 0.0) for r in group), 2)
        known = [
            int(r.get("input_tokens") or 0) + int(r.get("output_tokens") or 0)
            for r in group
            if r.get("input_tokens") is not None or r.get("output_tokens") is not None
        ]
        tokens = sum(known) if known else None
        total_seconds += seconds
        if tokens is not None:
            total_tokens += tokens
            any_tokens = True
        rows.append(
            {
                "role": role,
                "model": model,
                "calls": len(group),
                "seconds": seconds,
                "tokens": tokens,
            }
        )

    return {
        "rows": rows,
        "total_seconds": round(total_seconds, 2),
        "total_tokens": total_tokens if any_tokens else None,
    }


def _read_checkpoint_state(db_path: Path, run_id: str) -> tuple[dict[str, Any], bool]:
    """Read the latest LangGraph state and whether more nodes remain."""
    if not db_path.exists():
        return {}, False
    run_config = {"configurable": {"thread_id": run_id}}
    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_graph(config={}, checkpointer=checkpointer)
        snapshot = graph.get_state(run_config)
        values = dict(snapshot.values) if snapshot and snapshot.values else {}
        has_next = bool(snapshot and snapshot.next)
        return values, has_next


def _infer_status(
    meta: dict[str, Any],
    state: dict[str, Any],
    has_next: bool,
    is_active: bool,
) -> str:
    if is_active:
        return "running"
    if meta.get("status") in {"completed", "failed", "interrupted"}:
        return str(meta["status"])
    if state.get("draft") and not has_next:
        return "completed"
    if has_next or state.get("question"):
        return "interrupted"
    return "empty"


def get_run_detail(
    run_id: str,
    runs_dir: Path,
    active_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    """Load full state, metadata, and usage summary for one run."""
    db_path = _db_path(runs_dir, run_id)
    meta = _read_meta(runs_dir, run_id)
    if not db_path.exists() and not meta:
        return None

    state, has_next = _read_checkpoint_state(db_path, run_id)
    is_active = bool(active_ids and run_id in active_ids)
    status = _infer_status(meta, state, has_next, is_active)

    created_at = meta.get("created_at")
    if not created_at and db_path.exists():
        mtime = datetime.fromtimestamp(db_path.stat().st_mtime, tz=timezone.utc)
        created_at = mtime.astimezone().isoformat(timespec="seconds")

    usage = list(state.get("usage") or [])
    summary = summarize_usage(usage)

    return {
        "run_id": run_id,
        "project_id": meta.get("project_id") or "",
        "question": state.get("question") or meta.get("question") or "",
        "brief": state.get("brief") or "",
        "mode": meta.get("mode") or "unknown",
        "status": status,
        "resumable": status in {"interrupted", "failed"} and db_path.exists(),
        "created_at": created_at or "",
        "updated_at": meta.get("updated_at") or created_at or "",
        "error": meta.get("error"),
        "plan": list(state.get("plan") or []),
        "findings": list(state.get("findings") or []),
        "draft": state.get("draft") or "",
        "critique": state.get("critique") or "",
        "needs_revision": bool(state.get("needs_revision", False)),
        "revision_count": int(state.get("revision_count") or 0),
        "max_revisions": int(state.get("max_revisions") or 0),
        "escalations": list(state.get("escalations") or []),
        "usage": usage,
        "summary": summary,
    }


def list_runs(
    runs_dir: Path, active_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    """List all runs in ``runs_dir``, newest first."""
    if not runs_dir.exists():
        return []

    run_ids: set[str] = set()
    for p in runs_dir.iterdir():
        if p.suffix == ".sqlite":
            run_ids.add(p.stem)
        elif p.name.endswith(".meta.json"):
            run_ids.add(p.name[: -len(".meta.json")])

    items: list[dict[str, Any]] = []
    for run_id in run_ids:
        detail = get_run_detail(run_id, runs_dir, active_ids=active_ids)
        if not detail:
            continue
        models_used = sorted({row["model"] for row in detail["summary"]["rows"]})
        items.append(
            {
                "run_id": detail["run_id"],
                "project_id": detail["project_id"],
                "question": detail["question"],
                "mode": detail["mode"],
                "status": detail["status"],
                "resumable": detail["resumable"],
                "created_at": detail["created_at"],
                "subtasks": len(detail["plan"]),
                "findings": len(detail["findings"]),
                "revisions": detail["revision_count"],
                "escalations": detail["escalations"],
                "models_used": models_used,
                "total_seconds": detail["summary"]["total_seconds"],
                "total_tokens": detail["summary"]["total_tokens"],
            }
        )

    items.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return items


class RunManager:
    """Coordinates background graph runs and SSE event streaming."""

    def __init__(self, runs_dir: Path, default_config_path: str = "config.yaml"):
        self.runs_dir = runs_dir
        self.default_config_path = default_config_path
        self._lock = threading.Lock()
        self._active: set[str] = set()
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._subscribers: dict[str, list[queue.Queue[dict[str, Any] | None]]] = {}

    def active_ids(self) -> set[str]:
        with self._lock:
            return set(self._active)

    def _publish(self, run_id: str, event_type: str, data: dict[str, Any]) -> None:
        event = {"event": event_type, "data": data}
        with self._lock:
            self._history.setdefault(run_id, []).append(event)
            subs = list(self._subscribers.get(run_id, []))
        for q in subs:
            q.put(event)

    def _close_stream(self, run_id: str) -> None:
        with self._lock:
            self._active.discard(run_id)
            subs = list(self._subscribers.get(run_id, []))
        for q in subs:
            q.put(None)

    def subscribe(
        self, run_id: str
    ) -> tuple[list[dict[str, Any]], queue.Queue[dict[str, Any] | None], bool]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        with self._lock:
            history = list(self._history.get(run_id, []))
            is_active = run_id in self._active
            if is_active:
                self._subscribers.setdefault(run_id, []).append(q)
        return history, q, is_active

    def unsubscribe(self, run_id: str, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self._lock:
            subs = self._subscribers.get(run_id)
            if subs and q in subs:
                subs.remove(q)

    def start_run(
        self,
        question: str,
        mode: str = DEFAULT_MODE,
        config_path: str | None = None,
        fact_check: bool = False,
        target_language: str = "",
        project_id: str = "",
        agent_overrides: dict[str, dict[str, str]] | None = None,
    ) -> str:
        if mode not in MODE_NAMES:
            raise ValueError(f"Unknown mode: {mode!r}")
        run_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        meta = {
            "run_id": run_id,
            "project_id": project_id,
            "question": question,
            "mode": mode,
            "status": "running",
            "created_at": now,
            "updated_at": now,
            "config_path": config_path or self.default_config_path,
            "fact_check": fact_check,
            "target_language": target_language.strip(),
            "agent_overrides": agent_overrides or {},
            "error": None,
        }
        _write_meta(self.runs_dir, run_id, meta)
        with self._lock:
            self._active.add(run_id)
            self._history[run_id] = []

        thread = threading.Thread(
            target=self._execute_run,
            args=(run_id, question, mode, config_path or self.default_config_path, False),
            daemon=True,
        )
        thread.start()
        return run_id

    def resume_run(
        self,
        run_id: str,
        mode: str | None = None,
        config_path: str | None = None,
    ) -> str:
        db_path = _db_path(self.runs_dir, run_id)
        if not db_path.exists():
            raise FileNotFoundError(f"No checkpoint found for run {run_id!r}")
        with self._lock:
            if run_id in self._active:
                raise RuntimeError(f"Run {run_id!r} is already running")
            self._active.add(run_id)
            self._history[run_id] = []

        meta = _read_meta(self.runs_dir, run_id)
        chosen_mode = mode or meta.get("mode") or DEFAULT_MODE
        if chosen_mode not in MODE_NAMES:
            chosen_mode = DEFAULT_MODE
        chosen_config = config_path or meta.get("config_path") or self.default_config_path
        question = meta.get("question") or ""
        meta.update(
            {
                "run_id": run_id,
                "mode": chosen_mode,
                "status": "running",
                "updated_at": _now_iso(),
                "config_path": chosen_config,
                "error": None,
            }
        )
        meta.setdefault("created_at", _now_iso())
        _write_meta(self.runs_dir, run_id, meta)

        thread = threading.Thread(
            target=self._execute_run,
            args=(run_id, question, chosen_mode, chosen_config, True),
            daemon=True,
        )
        thread.start()
        return run_id

    def _execute_run(
        self,
        run_id: str,
        question: str,
        mode_name: str,
        config_path: str,
        resuming: bool,
    ) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        db_path = _db_path(self.runs_dir, run_id)
        meta = _read_meta(self.runs_dir, run_id)
        try:
            load_dotenv()
            config = load_config(config_path)
            _merge_saved_providers(config, self.runs_dir)
            apply_mode(config, mode_name)
            overrides = meta.get("agent_overrides")
            if isinstance(overrides, dict) and overrides:
                agents_cfg = config.setdefault("agents", {})
                if isinstance(agents_cfg, dict):
                    for role, spec in overrides.items():
                        if isinstance(spec, dict) and spec.get("provider") and spec.get("model"):
                            agents_cfg[role] = {
                                "provider": str(spec["provider"]),
                                "model": str(spec["model"]),
                            }
            _apply_config_to_env(config)
            if meta.get("fact_check"):
                config["fact_check"] = True
            if meta.get("target_language"):
                config["target_language"] = meta["target_language"]
            max_revisions = int(config.get("max_revisions", 2))

            self._publish(
                run_id,
                "log",
                {
                    "message": (
                        f"Resuming run {run_id} in {mode_name} mode..."
                        if resuming
                        else f"Started run {run_id} in {mode_name} mode..."
                    )
                },
            )

            run_config = {"configurable": {"thread_id": run_id}}
            with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
                graph = build_graph(config=config, checkpointer=checkpointer)
                if resuming:
                    snapshot = graph.get_state(run_config)
                    prior = dict(snapshot.values) if snapshot and snapshot.values else {}
                    if not prior:
                        raise RuntimeError(f"Checkpoint for run {run_id!r} is empty")
                    if prior.get("question"):
                        meta["question"] = prior["question"]
                    input_state: dict[str, Any] | None = None
                else:
                    input_state = {
                        "question": question,
                        "plan": [],
                        "findings": [],
                        "draft": "",
                        "critique": "",
                        "needs_revision": False,
                        "revision_count": 0,
                        "max_revisions": max_revisions,
                        "usage": [],
                        "escalations": [],
                        "escalate_writer": False,
                    }

                for stream_mode, chunk in graph.stream(
                    input_state, config=run_config, stream_mode=["updates", "custom"]
                ):
                    if stream_mode == "custom" and isinstance(chunk, dict):
                        self._publish(run_id, "activity", chunk)
                    elif stream_mode == "updates" and isinstance(chunk, dict):
                        for node, node_update in chunk.items():
                            self._emit_node_event(run_id, node, node_update)

            meta["status"] = "completed"
            meta["updated_at"] = _now_iso()
            meta["error"] = None
            _write_meta(self.runs_dir, run_id, meta)

            detail = get_run_detail(run_id, self.runs_dir)
            self._publish(run_id, "done", {"run": detail})
        except Exception as exc:
            meta["status"] = "failed"
            meta["updated_at"] = _now_iso()
            meta["error"] = f"{type(exc).__name__}: {exc}"
            _write_meta(self.runs_dir, run_id, meta)
            self._publish(run_id, "error", {"error": meta["error"], "run_id": run_id})
        finally:
            self._close_stream(run_id)

    def _emit_node_event(
        self, run_id: str, node: str, node_update: dict[str, Any]
    ) -> None:
        detail = get_run_detail(
            run_id, self.runs_dir, active_ids=self.active_ids()
        )
        msg = f"Completed stage: {node}"
        if node == "planner":
            plan = node_update.get("plan") or []
            msg = f"Planner created {len(plan)} sub-tasks"
        elif node == "researcher":
            findings = node_update.get("findings") or []
            titles = ", ".join(f.get("subtask_id", "") for f in findings)
            msg = f"Researcher finished {titles or 'sub-task'}"
        elif node == "writer":
            msg = "Writer produced Markdown draft"
        elif node == "fact_checker":
            msg = "Fact-checker verified claims against findings"
        elif node == "critic":
            if node_update.get("needs_revision"):
                msg = f"Critic requested revision (round {node_update.get('revision_count', 1)})"
            else:
                msg = "Critic approved draft"
        elif node == "translator":
            msg = "Translator translated final report"

        self._publish(
            run_id,
            "node",
            {
                "node": node,
                "message": msg,
                "escalations": list(node_update.get("escalations") or []),
                "usage": list(node_update.get("usage") or []),
                "run": detail,
            },
        )


class StartRunRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: str = Field(default=DEFAULT_MODE)
    config_path: str | None = None
    fact_check: bool = False
    target_language: str = ""
    project_id: str = ""


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = ""
    mode: str = Field(default=DEFAULT_MODE)
    agents: dict[str, dict[str, str]] = Field(default_factory=dict)
    fact_check: bool = False
    target_language: str = ""


class ProjectUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    mode: str | None = None
    agents: dict[str, dict[str, str]] | None = None
    fact_check: bool | None = None
    target_language: str | None = None


class ResumeRunRequest(BaseModel):
    mode: str | None = None
    config_path: str | None = None


class ProviderTestRequest(BaseModel):
    provider: str = Field(..., min_length=1)
    model: str = ""
    api_key: str | None = None
    base_url: str | None = None


class ProviderSaveRequest(BaseModel):
    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    api_key: str | None = None
    base_url: str | None = None


def _format_sse(event_type: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event_type}\ndata: {payload}\n\n"


def create_app(
    runs_dir: Path | None = None,
    default_config_path: str = "config.yaml",
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_runs_dir = runs_dir or DEFAULT_RUNS_DIR
    manager = RunManager(
        runs_dir=resolved_runs_dir, default_config_path=default_config_path
    )
    app = FastAPI(title="ResearchCrew Dashboard", version="0.3.0")
    app.state.run_manager = manager

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "dashboard.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/meta")
    def api_meta() -> dict[str, Any]:
        load_dotenv()
        cfg = load_config(default_config_path)
        _merge_saved_providers(cfg, resolved_runs_dir)
        return {
            "default_mode": DEFAULT_MODE,
            "modes": [
                {
                    "name": name,
                    "chinese_name": MODES[name]["chinese_name"],
                    "description": MODES[name]["description"],
                }
                for name in MODE_NAMES
            ],
            "agents": cfg.get("agents") or {},
            "models": cfg.get("models") or {},
            "default_config_path": default_config_path,
        }

    @app.get("/api/providers")
    def api_list_providers() -> dict[str, Any]:
        load_dotenv()
        cfg = load_config(default_config_path)
        _merge_saved_providers(cfg, resolved_runs_dir)
        builtins = []
        for name, spec in BUILTIN_PROVIDERS.items():
            key_env = str(spec["api_key_env"])
            builtins.append(
                {
                    "name": name,
                    "label": spec["label"],
                    "default_model": spec["default_model"],
                    "base_url": spec["base_url"] or "",
                    "api_key_env": key_env,
                    "protocol": spec["protocol"],
                    "configured": True if name == "ollama" else bool(os.getenv(key_env)),
                    "builtin": True,
                }
            )
        customs = []
        for name, entry in (cfg.get("custom_providers") or {}).items():
            if not isinstance(entry, dict):
                continue
            key_env = str(entry.get("api_key_env") or "")
            customs.append(
                {
                    "name": name,
                    "label": name,
                    "default_model": "",
                    "base_url": str(entry.get("base_url") or ""),
                    "api_key_env": key_env,
                    "protocol": "openai",
                    "configured": bool(key_env and os.getenv(key_env)),
                    "builtin": False,
                }
            )
        return {"providers": builtins + customs}

    @app.post("/api/providers/test")
    def api_test_provider(req: ProviderTestRequest) -> dict[str, Any]:
        load_dotenv()
        cfg = load_config(default_config_path)
        _merge_saved_providers(cfg, resolved_runs_dir)
        provider = req.provider.strip().lower()
        model = req.model.strip() or None
        api_key = req.api_key.strip() if req.api_key else None
        base_url = req.base_url.strip() if req.base_url else None
        custom_providers = cfg.get("custom_providers") or {}

        started = time.perf_counter()
        try:
            if provider not in BUILTIN_PROVIDERS and provider not in custom_providers:
                if not base_url or not api_key or not model:
                    raise ValueError(
                        "Custom provider test requires provider, model, base_url, and api_key."
                    )
                llm = ChatOpenAI(
                    model=model,
                    api_key=api_key,
                    base_url=base_url,
                    temperature=0.0,
                )
            else:
                llm = get_llm(
                    model=model,
                    provider=provider,
                    temperature=0.0,
                    custom_providers=custom_providers,
                    api_key=api_key,
                    base_url=base_url,
                )
            resp = llm.invoke("Reply with OK")
            latency_ms = round((time.perf_counter() - started) * 1000)
            return {
                "ok": True,
                "latency_ms": latency_ms,
                "reply": str(getattr(resp, "content", ""))[:120],
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    @app.post("/api/providers/save")
    def api_save_provider(req: ProviderSaveRequest) -> dict[str, Any]:
        provider = re.sub(r"[^a-z0-9_-]", "", req.provider.strip().lower())
        model = req.model.strip()
        if not provider or not model:
            raise HTTPException(
                status_code=400, detail="Provider and model must not be empty"
            )
        api_key = req.api_key.strip() if req.api_key else ""
        base_url = req.base_url.strip() if req.base_url else ""
        env_path = resolved_runs_dir.parent / ".env"

        saved = _load_saved_providers(resolved_runs_dir)
        if provider in BUILTIN_PROVIDERS:
            key_env = str(BUILTIN_PROVIDERS[provider]["api_key_env"])
            if api_key:
                _upsert_env_var(env_path, key_env, api_key)
        else:
            cfg = load_config(default_config_path)
            existing = (cfg.get("custom_providers") or {}).get(provider) or saved[
                "custom_providers"
            ].get(provider)
            key_env = (
                str(existing.get("api_key_env"))
                if isinstance(existing, dict) and existing.get("api_key_env")
                else f"{provider.upper().replace('-', '_')}_API_KEY"
            )
            effective_base = base_url or (
                str(existing.get("base_url")) if isinstance(existing, dict) else ""
            )
            if not effective_base:
                raise HTTPException(
                    status_code=400,
                    detail="base_url is required for a new custom provider",
                )
            saved["custom_providers"][provider] = {
                "base_url": effective_base,
                "api_key_env": key_env,
            }
            if api_key:
                _upsert_env_var(env_path, key_env, api_key)

        model_key = f"{provider}/{model}"
        saved["models"][model_key] = {
            "provider": provider,
            "model": model,
            "cost": 0 if provider == "ollama" else 2,
            "best_for": ["general", "analysis", "writing"],
        }
        _save_saved_providers(resolved_runs_dir, saved)
        return {"ok": True, "model_key": model_key, "provider": provider, "model": model}

    @app.get("/api/projects")
    def api_list_projects() -> dict[str, Any]:
        projects = _load_projects(resolved_runs_dir)
        runs = list_runs(resolved_runs_dir, active_ids=manager.active_ids())
        for proj in projects:
            pid = proj.get("id")
            proj["runs"] = [r for r in runs if r.get("project_id") == pid]
        unassigned = [r for r in runs if not r.get("project_id")]
        return {"projects": projects, "unassigned_runs": unassigned}

    @app.post("/api/projects", status_code=201)
    def api_create_project(req: ProjectCreateRequest) -> dict[str, Any]:
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Project name must not be empty")
        if req.mode not in MODE_NAMES:
            raise HTTPException(status_code=400, detail=f"Unknown mode {req.mode!r}")
        now = _now_iso()
        proj = {
            "id": uuid.uuid4().hex[:10],
            "name": name,
            "description": req.description.strip(),
            "mode": req.mode,
            "agents": req.agents,
            "fact_check": req.fact_check,
            "target_language": req.target_language.strip(),
            "created_at": now,
            "updated_at": now,
        }
        projects = _load_projects(resolved_runs_dir)
        projects.insert(0, proj)
        _save_projects(resolved_runs_dir, projects)
        return proj

    @app.patch("/api/projects/{project_id}")
    def api_update_project(project_id: str, req: ProjectUpdateRequest) -> dict[str, Any]:
        projects = _load_projects(resolved_runs_dir)
        for proj in projects:
            if proj.get("id") == project_id:
                if req.name is not None and req.name.strip():
                    proj["name"] = req.name.strip()
                if req.description is not None:
                    proj["description"] = req.description.strip()
                if req.mode is not None:
                    if req.mode not in MODE_NAMES:
                        raise HTTPException(status_code=400, detail=f"Unknown mode {req.mode!r}")
                    proj["mode"] = req.mode
                if req.agents is not None:
                    proj["agents"] = req.agents
                if req.fact_check is not None:
                    proj["fact_check"] = req.fact_check
                if req.target_language is not None:
                    proj["target_language"] = req.target_language.strip()
                proj["updated_at"] = _now_iso()
                _save_projects(resolved_runs_dir, projects)
                return proj
        raise HTTPException(status_code=404, detail=f"Project {project_id!r} not found")

    @app.post("/api/projects/{project_id}/runs", status_code=202)
    def api_start_project_run(project_id: str, req: StartRunRequest) -> dict[str, Any]:
        proj = get_project(resolved_runs_dir, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project {project_id!r} not found")
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question must not be empty")
        mode = req.mode or proj.get("mode") or DEFAULT_MODE
        if mode not in MODE_NAMES:
            raise HTTPException(status_code=400, detail=f"Unknown mode {mode!r}")
        fact_check = (
            req.fact_check
            if req.fact_check is not None
            else bool(proj.get("fact_check", False))
        )
        run_id = manager.start_run(
            question=question,
            mode=mode,
            config_path=req.config_path,
            fact_check=fact_check,
            target_language=req.target_language or proj.get("target_language", ""),
            project_id=project_id,
            agent_overrides=proj.get("agents") or {},
        )
        return {"run_id": run_id, "project_id": project_id, "status": "running"}

    @app.get("/api/runs")
    def api_list_runs() -> dict[str, Any]:
        return {
            "runs": list_runs(resolved_runs_dir, active_ids=manager.active_ids())
        }

    @app.get("/api/runs/{run_id}")
    def api_get_run(run_id: str) -> dict[str, Any]:
        detail = get_run_detail(
            run_id, resolved_runs_dir, active_ids=manager.active_ids()
        )
        if not detail:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return detail

    @app.post("/api/runs", status_code=202)
    def api_start_run(req: StartRunRequest) -> dict[str, Any]:
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question must not be empty")
        if req.mode not in MODE_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown mode {req.mode!r}; expected one of {MODE_NAMES}",
            )
        run_id = manager.start_run(
            question=question,
            mode=req.mode,
            config_path=req.config_path,
            fact_check=req.fact_check,
            target_language=req.target_language,
        )
        return {"run_id": run_id, "status": "running"}

    @app.post("/api/runs/{run_id}/resume", status_code=202)
    def api_resume_run(
        run_id: str, req: ResumeRunRequest | None = None
    ) -> dict[str, Any]:
        body = req or ResumeRunRequest()
        if body.mode and body.mode not in MODE_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown mode {body.mode!r}; expected one of {MODE_NAMES}",
            )
        try:
            manager.resume_run(
                run_id=run_id, mode=body.mode, config_path=body.config_path
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"run_id": run_id, "status": "running"}

    @app.get("/api/runs/{run_id}/stream")
    async def api_stream_run(run_id: str) -> StreamingResponse:
        history, q, is_active = manager.subscribe(run_id)
        detail = get_run_detail(
            run_id, resolved_runs_dir, active_ids=manager.active_ids()
        )
        if not history and not is_active and not detail:
            manager.unsubscribe(run_id, q)
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")

        async def event_gen():
            try:
                for item in history:
                    yield _format_sse(item["event"], item["data"])
                if not is_active:
                    if not history and detail:
                        yield _format_sse("done", {"run": detail})
                    return
                while True:
                    try:
                        item = await asyncio.to_thread(q.get, True, 0.5)
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    yield _format_sse(item["event"], item["data"])
            finally:
                manager.unsubscribe(run_id, q)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/api/compare")
    def api_compare_runs(
        a: str = Query(..., description="First run_id"),
        b: str = Query(..., description="Second run_id"),
    ) -> dict[str, Any]:
        active = manager.active_ids()
        run_a = get_run_detail(a, resolved_runs_dir, active_ids=active)
        run_b = get_run_detail(b, resolved_runs_dir, active_ids=active)
        if not run_a:
            raise HTTPException(status_code=404, detail=f"Run {a!r} not found")
        if not run_b:
            raise HTTPException(status_code=404, detail=f"Run {b!r} not found")
        return {"a": run_a, "b": run_b}

    return app


def main(argv: list[str] | None = None) -> int:
    """Launch the local ResearchCrew Web Dashboard."""
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="researchcrew-web",
        description="Launch the local ResearchCrew Web Dashboard.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Default YAML config path (default: config.yaml)",
    )
    args = parser.parse_args(argv)
    os.environ.setdefault("RESEARCHCREW_CONFIG", args.config)
    app = create_app(default_config_path=args.config)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
