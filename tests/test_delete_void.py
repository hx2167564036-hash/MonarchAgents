"""Delete-agent / void-task endpoints and backend message localization.

Beginners make mistakes: a wrongly registered agent and a wrongly issued
edict both need an undo. Deleting an agent that still holds an active
position is refused with guidance; voiding a task removes it (and its
subtasks) from the active lists, while a presented task is a completed
record and stays.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from monarchagents.adapters import AgentResult
from monarchagents.web import create_app


class _OkAdapter:
    def dispatch(self, prompt: str, *, cwd=None, timeout=180):  # noqa: ARG002
        if "coordinator" in prompt:
            return AgentResult(content='{"items": []}', model="fake")
        if "accepting a deliverable" in prompt:
            return AgentResult(content='{"approved": true, "reason": "fine"}', model="fake")
        return AgentResult(content="done", model="fake")


def _client(tmp_path):
    app = create_app(
        db_path=tmp_path / "monarch.sqlite",
        adapter_factory=lambda a: _OkAdapter(),
    )
    return TestClient(app, raise_server_exceptions=False), app.state.engine


def test_delete_unappointed_agent(tmp_path):
    client, engine = _client(tmp_path)
    engine.repo.register_agent("Temp", "api", agent_id="agt_tmp")
    res = client.delete("/api/agents/agt_tmp")
    assert res.status_code == 200
    assert engine.repo.get_agent("agt_tmp") is None


def test_delete_missing_agent_is_404(tmp_path):
    client, _ = _client(tmp_path)
    assert client.delete("/api/agents/agt_nope").status_code == 404


def test_delete_appointed_agent_is_refused_with_guidance(tmp_path):
    client, engine = _client(tmp_path)
    engine.repo.register_agent("Cab", "api", agent_id="agt_cab")
    engine.repo.appoint_position(
        "cabinet", "Lead", "monarch", "agt_cab", position_id="pos_cab"
    )
    res = client.delete("/api/agents/agt_cab")
    assert res.status_code == 400
    assert "任命" in res.json()["detail"]
    assert engine.repo.get_agent("agt_cab") is not None


def test_void_task_hides_it_and_cascades(tmp_path):
    client, engine = _client(tmp_path)
    parent = engine.repo.create_task(edict="wrong edict", status="awaiting_confirmation")
    sub = engine.repo.create_task(
        edict="sub", status="dispatched", parent_id=parent["id"]
    )
    res = client.post(f"/api/tasks/{parent['id']}/void")
    assert res.status_code == 200
    assert res.json()["task"]["status"] == "voided"
    assert engine.repo.get_task(sub["id"])["status"] == "voided"
    listed = client.get("/api/tasks").json()["tasks"]
    assert all(t["id"] != parent["id"] for t in listed)


def test_void_presented_task_is_refused(tmp_path):
    client, engine = _client(tmp_path)
    done = engine.repo.create_task(edict="finished", status="presented")
    res = client.post(f"/api/tasks/{done['id']}/void")
    assert res.status_code == 400
    assert engine.repo.get_task(done["id"])["status"] == "presented"


def test_void_missing_task_is_404(tmp_path):
    client, _ = _client(tmp_path)
    assert client.post("/api/tasks/tsk_nope/void").status_code == 404


def test_system_messages_follow_language(tmp_path):
    client, engine = _client(tmp_path)
    engine.repo.register_agent("Cab", "api", agent_id="agt_cab")
    engine.repo.register_agent("Min", "api", agent_id="agt_min")
    engine.repo.appoint_position(
        "cabinet", "Lead", "monarch", "agt_cab", position_id="pos_cab"
    )
    engine.repo.appoint_position(
        "minister", "Work", "cabinet", "agt_min", position_id="pos_min"
    )
    res = client.post("/api/tasks", json={"edict": "写一句话"})
    assert res.status_code == 201
    task_id = res.json()["task"]["id"]
    contents = [m["content"] for m in engine.repo.list_messages(task_id)]
    assert any("清单" in c for c in contents)
