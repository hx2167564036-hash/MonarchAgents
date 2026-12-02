"""UI-connected API keys and the connection-test endpoint.

Covers: per-agent keys entered in the UI are stored in the agent config and
forwarded to the LLM factory; HTTP responses never leak the key; and
POST /api/agents/test reports success/failure as data (ok flag), not errors.
"""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from monarchagents.adapters import AgentResult
from monarchagents.adapters import api as api_adapter_mod
from monarchagents.web import create_app

SECRET = "sk-test-secret-1234567890"


class _OkAdapter:
    def dispatch(self, prompt: str, *, cwd=None, timeout=180):  # noqa: ARG002
        return AgentResult(content="ok", model="deepseek/deepseek-chat", seconds=0.1)


class _MissingKeyAdapter:
    def dispatch(self, prompt: str, *, cwd=None, timeout=180):  # noqa: ARG002
        raise ValueError("DEEPSEEK_API_KEY is not set. Add your DeepSeek key...")


def _client(tmp_path, factory):
    app = create_app(db_path=tmp_path / "monarch.sqlite", adapter_factory=factory)
    return TestClient(app, raise_server_exceptions=False), app


def test_agent_key_is_stored_but_never_returned(tmp_path):
    client, app = _client(tmp_path, lambda a: _OkAdapter())
    res = client.post(
        "/api/agents",
        json={
            "name": "DeepSeek",
            "adapter_type": "api",
            "config": {"provider": "deepseek", "model": "deepseek-chat", "api_key": SECRET},
        },
    )
    assert res.status_code == 201
    assert SECRET not in res.text
    assert res.json()["config"]["api_key_set"] is True

    # The engine still sees the real key (dispatch depends on it).
    stored = app.state.engine.repo.list_agents()[0]
    assert stored["config"]["api_key"] == SECRET

    listing = client.get("/api/agents")
    assert SECRET not in listing.text
    assert listing.json()["agents"][0]["config"]["api_key_set"] is True


def test_agent_without_key_reports_key_missing(tmp_path):
    client, _ = _client(tmp_path, lambda a: _OkAdapter())
    client.post(
        "/api/agents",
        json={"name": "DS", "adapter_type": "api", "config": {"provider": "deepseek"}},
    )
    agent = client.get("/api/agents").json()["agents"][0]
    assert agent["config"]["api_key_set"] is False


def test_connection_test_api_success(tmp_path):
    client, _ = _client(tmp_path, lambda a: _OkAdapter())
    res = client.post(
        "/api/agents/test",
        json={"adapter_type": "api", "config": {"provider": "deepseek", "api_key": SECRET}},
    )
    assert res.status_code == 200
    assert res.json()["ok"] is True
    assert res.json()["model"] == "deepseek/deepseek-chat"


def test_connection_test_api_failure_is_ok_false_not_500(tmp_path):
    client, _ = _client(tmp_path, lambda a: _MissingKeyAdapter())
    res = client.post(
        "/api/agents/test",
        json={"adapter_type": "api", "config": {"provider": "deepseek"}},
    )
    assert res.status_code == 200
    assert res.json()["ok"] is False
    assert "DEEPSEEK_API_KEY is not set" in res.json()["message"]


def test_connection_test_saved_agent(tmp_path):
    client, app = _client(tmp_path, lambda a: _OkAdapter())
    app.state.engine.repo.register_agent(
        "DeepSeek", "api", {"provider": "deepseek", "api_key": SECRET}, agent_id="agt_1"
    )
    res = client.post("/api/agents/test", json={"adapter_type": "api", "agent_id": "agt_1"})
    assert res.json()["ok"] is True


def test_connection_test_unknown_cli_is_ok_false(tmp_path):
    client, _ = _client(tmp_path, lambda a: _OkAdapter())
    res = client.post(
        "/api/agents/test",
        json={"adapter_type": "cli", "config": {"cli_kind": "no_such_cli"}},
    )
    assert res.status_code == 200
    assert res.json()["ok"] is False


def _write_stub(tmp_path, body: str):
    stub = tmp_path / "stub-cli"
    stub.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    stub.chmod(0o755)
    return str(stub)


def test_connection_test_cli_runs_a_real_probe(tmp_path):
    # A stub "codex" binary that answers in codex JSONL: presence alone
    # must not be enough -- the endpoint has to actually run it.
    stub = _write_stub(
        tmp_path,
        "import json, sys\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'text': 'ok'}}))\n",
    )
    client, _ = _client(tmp_path, None)
    res = client.post(
        "/api/agents/test",
        json={"adapter_type": "cli", "config": {"cli_kind": "codex", "binary": stub}},
    )
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_connection_test_cli_failure_is_short_and_readable(tmp_path):
    stub = _write_stub(
        tmp_path,
        "import sys\n"
        "for i in range(40):\n"
        "    print(f'ERROR {i}: failed to connect: 401 Unauthorized', file=sys.stderr)\n"
        "sys.exit(1)\n",
    )
    client, _ = _client(tmp_path, None)
    res = client.post(
        "/api/agents/test",
        json={"adapter_type": "cli", "config": {"cli_kind": "codex", "binary": stub}},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is False
    assert "401" in body["message"]
    assert len(body["message"]) <= 320


def test_api_adapter_forwards_key_and_base_url(monkeypatch):
    captured: dict = {}

    def fake_get_llm(**kwargs):
        captured.update(kwargs)
        return object()

    def fake_invoke(llm, call, **kwargs):  # noqa: ARG001
        return SimpleNamespace(content="ok", usage_metadata=None)

    monkeypatch.setattr(api_adapter_mod, "get_llm", fake_get_llm)
    monkeypatch.setattr(api_adapter_mod, "invoke_with_fallback", fake_invoke)

    adapter = api_adapter_mod.APIAdapter(
        provider="deepseek",
        model="deepseek-chat",
        api_key=SECRET,
        base_url="https://relay.example.com/v1",
    )
    res = adapter.dispatch("hello")
    assert res.content == "ok"
    assert captured["api_key"] == SECRET
    assert captured["base_url"] == "https://relay.example.com/v1"
