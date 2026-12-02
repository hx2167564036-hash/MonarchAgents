"""Interrupted-work sweep: a restarted app must not show ghost tasks.

Execution runs inside the app process, so tasks left in in-flight states by
a previous (closed/killed) session are dead. On startup: a task that never
received its checklist is removed; a task interrupted mid-execution is moved
to escalation so the user decides its fate.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from monarchagents.web import create_app


def test_startup_sweep_removes_unaccepted_and_escalates_interrupted(tmp_path):
    db = tmp_path / "monarch.sqlite"
    app = create_app(db_path=db)
    repo = app.state.engine.repo

    ghost = repo.create_task(edict="never clarified", status="clarifying")
    stuck = repo.create_task(edict="was executing", status="in_progress")
    sub = repo.create_task(
        edict="sub", status="in_progress", parent_id=stuck["id"]
    )
    stable = repo.create_task(edict="waiting for user", status="awaiting_confirmation")

    # Simulate a restart: a fresh app on the same database.
    app2 = create_app(db_path=db)
    repo2 = app2.state.engine.repo

    assert repo2.get_task(ghost["id"]) is None
    assert repo2.get_task(stuck["id"])["status"] == "escalation_needed"
    assert repo2.get_task(sub["id"])["status"] == "escalation_needed"
    assert repo2.get_task(stable["id"])["status"] == "awaiting_confirmation"
    messages = repo2.list_messages(stuck["id"])
    assert any("中断" in m["content"] for m in messages)


def test_submit_provider_error_returns_400_not_500(tmp_path):
    class OpenAIAuthenticationError(Exception):
        pass

    class _AuthFailAdapter:
        def dispatch(self, prompt: str, *, cwd=None, timeout=180):  # noqa: ARG002
            raise OpenAIAuthenticationError("Error code: 401 - key invalid")

    app = create_app(
        db_path=tmp_path / "monarch.sqlite",
        adapter_factory=lambda a: _AuthFailAdapter(),
    )
    client = TestClient(app, raise_server_exceptions=False)
    engine = app.state.engine
    engine.repo.register_agent("Cab", "api", agent_id="agt_cab")
    engine.repo.appoint_position(
        "cabinet", "Lead", "monarch", "agt_cab", position_id="pos_cab"
    )

    res = client.post("/api/tasks", json={"edict": "Plan a weekend trip"})
    assert res.status_code == 400
    assert "401" in res.json()["detail"]
    assert engine.repo.list_tasks() == []
