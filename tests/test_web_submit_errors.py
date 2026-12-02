"""Fresh-user error paths: submitting an edict must never produce a bare 500.

Regression test for the first-run dead end where a cabinet API agent without
a configured API key made POST /api/tasks fail with HTTP 500, because the
LLM factory's ValueError escaped the endpoint uncaught.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from monarchagents.web import create_app


class _MissingKeyAdapter:
    """Simulates an API adapter whose provider key is not configured."""

    def dispatch(self, prompt: str, *, cwd=None, timeout=180):  # noqa: ARG002
        raise ValueError(
            "DEEPSEEK_API_KEY is not set. Add your DeepSeek key to a .env file "
            "or set the DEEPSEEK_API_KEY environment variable."
        )


def test_submit_edict_with_missing_api_key_returns_400_not_500(tmp_path):
    app = create_app(
        db_path=tmp_path / "monarch.sqlite",
        adapter_factory=lambda a: _MissingKeyAdapter(),
    )
    client = TestClient(app, raise_server_exceptions=False)

    engine = app.state.engine
    engine.repo.register_agent("Cab", "api", agent_id="agt_cab")
    engine.repo.appoint_position(
        "cabinet", "Lead", "monarch", "agt_cab", position_id="pos_cab"
    )

    res = client.post("/api/tasks", json={"edict": "Plan a weekend trip"})
    assert res.status_code == 400
    assert "DEEPSEEK_API_KEY is not set" in res.json()["detail"]
    # A rejected submit must not leave a ghost task stuck in "clarifying".
    assert engine.repo.list_tasks() == []


def test_submit_edict_without_cabinet_returns_400(tmp_path):
    app = create_app(
        db_path=tmp_path / "monarch.sqlite",
        adapter_factory=lambda a: _MissingKeyAdapter(),
    )
    client = TestClient(app, raise_server_exceptions=False)

    res = client.post("/api/tasks", json={"edict": "Plan a weekend trip"})
    assert res.status_code == 400
    # Default UI language is Chinese: the error must be Chinese too.
    assert "内阁" in res.json()["detail"]
    assert app.state.engine.repo.list_tasks() == []
