"""Tests for the ResearchCrew Web Dashboard (v0.3)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite import SqliteSaver

from researchcrew.agents import Critique, Plan, PlanItem
from researchcrew.graph import build_graph
from researchcrew.web import create_app, summarize_usage


def _seed_checkpoint(
    runs_dir: Path,
    run_id: str,
    question: str,
    *,
    interrupt_before: list[str] | None = None,
    monkeypatch=None,
) -> None:
    """Run a tiny mocked graph into ``runs/<run_id>.sqlite``."""
    from types import SimpleNamespace

    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, _prompt):
            if self._schema is Plan:
                return Plan(
                    subtasks=[
                        PlanItem(
                            title="Core concepts",
                            query="multi-agent core concepts",
                            description="Explain core concepts.",
                            difficulty="easy",
                            needs=["fact_lookup"],
                        )
                    ]
                )
            return Critique(
                needs_revision=False,
                feedback="Looks solid.",
                escalate_writer=False,
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

        def invoke(self, _prompt):
            return SimpleNamespace(
                content="# Mock Report\n\nFindings summary.",
                usage_metadata={"input_tokens": 100, "output_tokens": 50},
            )

    monkeypatch.setattr("researchcrew.agents.get_llm_for_role", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr("researchcrew.agents.get_llm_by_key", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr(
        "researchcrew.agents.search_web",
        lambda q, **k: [{"title": "Doc", "url": "https://example.com", "snippet": "Text"}],
    )
    monkeypatch.setattr("researchcrew.agents.fetch_url", lambda u, **k: "Page content.")

    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = runs_dir / f"{run_id}.sqlite"
    run_config = {"configurable": {"thread_id": run_id}}
    initial = {
        "question": question,
        "plan": [],
        "findings": [],
        "draft": "",
        "critique": "",
        "needs_revision": False,
        "revision_count": 0,
        "max_revisions": 1,
        "usage": [],
        "escalations": [],
        "escalate_writer": False,
    }
    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_graph(config={}, checkpointer=cp, interrupt_before=interrupt_before)
        graph.invoke(initial, config=run_config)


def test_summarize_usage_preserves_none_tokens():
    summary = summarize_usage(
        [
            {
                "role": "planner",
                "model": "baifan/deepseek-v4.1-flash-eco",
                "seconds": 1.25,
                "input_tokens": None,
                "output_tokens": None,
            },
            {
                "role": "writer",
                "model": "baifan/deepseek-v4.1-flash-eco",
                "seconds": 2.5,
                "input_tokens": 200,
                "output_tokens": 100,
            },
        ]
    )
    assert summary["total_seconds"] == 3.75
    assert summary["total_tokens"] == 300
    assert summary["rows"][0]["tokens"] is None
    assert summary["rows"][1]["tokens"] == 300


def test_dashboard_html_and_meta(tmp_path):
    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert "ResearchCrew" in res.text

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    data = meta.json()
    assert [m["name"] for m in data["modes"]] == ["eco", "balanced", "quality"]


def test_list_inspect_and_compare_cli_runs(tmp_path, monkeypatch):
    _seed_checkpoint(tmp_path, "cli-run-1", "Question A?", monkeypatch=monkeypatch)
    _seed_checkpoint(tmp_path, "cli-run-2", "Question B?", monkeypatch=monkeypatch)

    client = TestClient(create_app(runs_dir=tmp_path))

    listed = client.get("/api/runs")
    assert listed.status_code == 200
    runs = listed.json()["runs"]
    assert len(runs) == 2
    assert {r["run_id"] for r in runs} == {"cli-run-1", "cli-run-2"}
    assert all(r["status"] == "completed" for r in runs)

    detail = client.get("/api/runs/cli-run-1")
    assert detail.status_code == 200
    assert detail.json()["question"] == "Question A?"
    assert "# Mock Report" in detail.json()["draft"]

    cmp_res = client.get("/api/compare?a=cli-run-1&b=cli-run-2")
    assert cmp_res.status_code == 200
    cmp_data = cmp_res.json()
    assert cmp_data["a"]["run_id"] == "cli-run-1"
    assert cmp_data["b"]["run_id"] == "cli-run-2"


def test_start_run_streams_sse_and_completes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, _prompt):
            if self._schema is Plan:
                return Plan(
                    subtasks=[
                        PlanItem(
                            title="Overview",
                            query="overview query",
                            description="Overview.",
                            difficulty="easy",
                            needs=["fact_lookup"],
                        )
                    ]
                )
            return Critique(needs_revision=False, feedback="Good.", escalate_writer=False)

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

        def invoke(self, _prompt):
            return SimpleNamespace(
                content="# Live Report\n\nContent.",
                usage_metadata={"input_tokens": 50, "output_tokens": 25},
            )

    monkeypatch.setattr("researchcrew.agents.get_llm_for_role", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr("researchcrew.agents.get_llm_by_key", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr(
        "researchcrew.agents.search_web",
        lambda q, **k: [{"title": "T", "url": "https://example.com", "snippet": "S"}],
    )
    monkeypatch.setattr("researchcrew.agents.fetch_url", lambda u, **k: "Page.")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("provider: deepseek\n", encoding="utf-8")

    client = TestClient(create_app(runs_dir=tmp_path, default_config_path=str(cfg_path)))

    bad = client.post("/api/runs", json={"question": "   ", "mode": "eco"})
    assert bad.status_code == 400

    res = client.post(
        "/api/runs",
        json={
            "question": "How do agents collaborate?",
            "mode": "eco",
            "config_path": str(cfg_path),
        },
    )
    assert res.status_code == 202
    run_id = res.json()["run_id"]

    with client.stream("GET", f"/api/runs/{run_id}/stream") as stream:
        body = "".join(stream.iter_text())
    assert "event: activity" in body
    assert "web_search" in body
    assert "event: done" in body
    assert "# Live Report" in body

    final = client.get(f"/api/runs/{run_id}").json()
    assert final["status"] == "completed"
    assert final["mode"] == "eco"


def test_resume_interrupted_run(tmp_path, monkeypatch):
    _seed_checkpoint(
        tmp_path,
        "paused-1",
        "Paused question?",
        interrupt_before=["writer"],
        monkeypatch=monkeypatch,
    )
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("provider: deepseek\n", encoding="utf-8")

    client = TestClient(create_app(runs_dir=tmp_path, default_config_path=str(cfg_path)))
    pre = client.get("/api/runs/paused-1").json()
    assert pre["status"] == "interrupted"
    assert pre["resumable"] is True

    res = client.post("/api/runs/paused-1/resume", json={"mode": "balanced"})
    assert res.status_code == 202

    # Wait briefly for background thread to finish
    for _ in range(40):
        cur = client.get("/api/runs/paused-1").json()
        if cur["status"] == "completed":
            break
        time.sleep(0.05)

    assert cur["status"] == "completed"
    assert "# Mock Report" in cur["draft"]
    meta = json.loads((tmp_path / "paused-1.meta.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "balanced"


def test_missing_run_returns_404(tmp_path):
    client = TestClient(create_app(runs_dir=tmp_path))
    assert client.get("/api/runs/nope").status_code == 404
    assert client.post("/api/runs/nope/resume").status_code == 404


def test_projects_and_isolated_sessions(tmp_path, monkeypatch):
    from types import SimpleNamespace

    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, _prompt):
            if self._schema is Plan:
                return Plan(
                    subtasks=[
                        PlanItem(
                            title="Overview",
                            query="overview",
                            description="Overview.",
                            difficulty="easy",
                            needs=["fact_lookup"],
                        )
                    ]
                )
            return Critique(needs_revision=False, feedback="Good.", escalate_writer=False)

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

        def invoke(self, _prompt):
            return SimpleNamespace(
                content="# Project Report\n\nDone.",
                usage_metadata={"input_tokens": 20, "output_tokens": 10},
            )

    monkeypatch.setattr("researchcrew.agents.get_llm_for_role", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr("researchcrew.agents.get_llm_by_key", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr(
        "researchcrew.agents.search_web",
        lambda q, **k: [{"title": "T", "url": "https://example.com", "snippet": "S"}],
    )
    monkeypatch.setattr("researchcrew.agents.fetch_url", lambda u, **k: "Page.")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("provider: deepseek\n", encoding="utf-8")
    client = TestClient(create_app(runs_dir=tmp_path, default_config_path=str(cfg_path)))

    created = client.post(
        "/api/projects",
        json={
            "name": "AI Survey",
            "mode": "eco",
            "agents": {"writer": {"provider": "openai", "model": "gpt-4o"}},
            "target_language": "Japanese",
        },
    )
    assert created.status_code == 201
    pid = created.json()["id"]

    updated = client.patch(
        f"/api/projects/{pid}",
        json={"name": "AI Survey v2"},
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "AI Survey v2"

    started = client.post(
        f"/api/projects/{pid}/runs",
        json={"question": "What is new?", "config_path": str(cfg_path)},
    )
    assert started.status_code == 202
    rid = started.json()["run_id"]
    assert started.json()["project_id"] == pid

    for _ in range(40):
        cur = client.get(f"/api/runs/{rid}").json()
        if cur["status"] == "completed":
            break
        time.sleep(0.05)

    assert cur["status"] == "completed"
    listed = client.get("/api/projects").json()
    assert len(listed["projects"]) == 1
    assert listed["projects"][0]["runs"][0]["run_id"] == rid


def test_providers_list_test_and_save(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("provider: deepseek\n", encoding="utf-8")

    client = TestClient(create_app(runs_dir=runs_dir, default_config_path=str(cfg_path)))

    plist = client.get("/api/providers").json()["providers"]
    names = {p["name"] for p in plist}
    expected = {
        "deepseek",
        "openai",
        "anthropic",
        "gemini",
        "openrouter",
        "qwen",
        "kimi",
        "glm",
        "grok",
        "ollama",
    }
    assert expected <= names
    gemini = next(p for p in plist if p["name"] == "gemini")
    assert gemini["configured"] is True

    # Mock invoke on ChatOpenAI for connection test
    monkeypatch.setattr(
        "langchain_openai.ChatOpenAI.invoke",
        lambda self, prompt: SimpleNamespace(content="OK"),
    )
    ok_res = client.post(
        "/api/providers/test",
        json={"provider": "gemini", "model": "gemini-2.5-flash"},
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["ok"] is True
    assert ok_res.json()["reply"] == "OK"

    # Save a custom OpenAI-compatible provider
    save_res = client.post(
        "/api/providers/save",
        json={
            "provider": "myrelay",
            "model": "claude-3-7-sonnet",
            "base_url": "https://relay.example.com/v1",
            "api_key": "sk-relay-secret",
        },
    )
    assert save_res.status_code == 200
    assert save_res.json()["model_key"] == "myrelay/claude-3-7-sonnet"
    assert (tmp_path / ".env").exists()
    assert "MYRELAY_API_KEY=sk-relay-secret" in (tmp_path / ".env").read_text(encoding="utf-8")

    meta = client.get("/api/meta").json()
    assert "myrelay/claude-3-7-sonnet" in meta["models"]
