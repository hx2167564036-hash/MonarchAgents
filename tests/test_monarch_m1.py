"""M1 core loop tests: positions, checklist, rework, escalation, CLI adapters."""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from monarchagents.adapters import AgentResult, CLIAdapter
from monarchagents.adapters.cli import parse_cli_output
from monarchagents.core import CourtEngine
from monarchagents.web import create_app


class _ScriptedAdapter:
    """Deterministic fake adapter returning scripted responses in sequence."""

    def __init__(self, responses: list[AgentResult]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def dispatch(self, prompt: str, *, cwd=None, timeout=180) -> AgentResult:  # noqa: ARG002
        self.prompts.append(prompt)
        return self._responses.pop(0)


def test_cli_output_parsers_for_all_three_clis():
    claude_out = "\n".join(
        [
            json.dumps(
                {
                    "type": "assistant",
                    "message": {"content": [{"type": "text", "text": "Drafting..."}]},
                }
            ),
            json.dumps(
                {
                    "type": "result",
                    "result": "Final Claude answer",
                    "usage": {"input_tokens": 12, "output_tokens": 8},
                }
            ),
        ]
    )
    text, events, in_t, out_t = parse_cli_output("claude_code", claude_out)
    assert "Final Claude answer" in text
    assert (in_t, out_t) == (12, 8)
    assert len(events) == 2

    codex_out = json.dumps(
        {
            "type": "item.completed",
            "item": {"text": "Codex result"},
            "usage": {"input_tokens": 5, "output_tokens": 4},
        }
    )
    text, _, in_t, out_t = parse_cli_output("codex", codex_out)
    assert text == "Codex result"
    assert (in_t, out_t) == (5, 4)

    gemini_out = json.dumps(
        {"response": "Gemini result", "stats": {"input_tokens": 7, "output_tokens": 3}}
    )
    text, _, in_t, out_t = parse_cli_output("gemini_cli", gemini_out)
    assert text == "Gemini result"
    assert (in_t, out_t) == (7, 3)


def test_cli_adapter_runs_subprocess(monkeypatch):
    def fake_run(cmd, **kwargs):  # noqa: ARG001
        assert cmd[0] == "claude"
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"type": "result", "result": "CLI OK"}),
            stderr="",
        )

    monkeypatch.setattr("monarchagents.adapters.cli.subprocess.run", fake_run)
    res = CLIAdapter("claude_code").dispatch("hello")
    assert res.content == "CLI OK"
    assert res.model == "cli/claude_code"


def test_m1_full_loop_with_rejection_rework_and_audit_trail(tmp_path):
    cabinet_adapter = _ScriptedAdapter(
        [
            # 1. Clarify & propose checklist
            AgentResult(
                content=json.dumps(
                    {
                        "summary": "Split into 1 research sub-task.",
                        "questions": ["Any specific focus?"],
                        "items": [
                            {
                                "id": "S1",
                                "title": "Survey multi-agent patterns",
                                "position_id": "pos_minister",
                                "standard": "Include 2 concrete patterns.",
                                "reports_to": "cabinet",
                            }
                        ],
                    }
                ),
                model="deepseek/deepseek-chat",
                seconds=0.5,
                input_tokens=100,
                output_tokens=60,
            ),
            # 2. First acceptance -> reject with mandatory reason
            AgentResult(
                content=json.dumps(
                    {"approved": False, "reason": "Missing 2 concrete patterns."}
                ),
                model="deepseek/deepseek-chat",
                seconds=0.3,
                input_tokens=80,
                output_tokens=20,
            ),
            # 3. Second acceptance -> approve
            AgentResult(
                content=json.dumps(
                    {"approved": True, "reason": "Verified 2 patterns included."}
                ),
                model="deepseek/deepseek-chat",
                seconds=0.3,
                input_tokens=90,
                output_tokens=20,
            ),
        ]
    )
    minister_adapter = _ScriptedAdapter(
        [
            AgentResult(content="Initial thin draft.", model="cli/claude_code", seconds=1.0),
            AgentResult(
                content="Revised report with Supervisor & Debate patterns.",
                model="cli/claude_code",
                seconds=1.2,
                input_tokens=50,
                output_tokens=40,
            ),
        ]
    )

    def factory(agent):
        return cabinet_adapter if agent["id"] == "agt_cabinet" else minister_adapter

    engine = CourtEngine(tmp_path / "monarch.sqlite", adapter_factory=factory)
    engine.repo.register_agent(
        "Cabinet API", "api", {"provider": "deepseek"}, agent_id="agt_cabinet"
    )
    engine.repo.register_agent(
        "Claude Code", "cli", {"cli_kind": "claude_code"}, agent_id="agt_claude"
    )
    engine.repo.appoint_position(
        "cabinet",
        "Coordinate and accept work",
        reports_to="monarch",
        agent_id="agt_cabinet",
        position_id="pos_cabinet",
    )
    engine.repo.appoint_position(
        "minister",
        "Research & synthesis",
        reports_to="cabinet",
        agent_id="agt_claude",
        position_id="pos_minister",
    )

    submitted = engine.submit_edict("Research multi-agent patterns")
    task_id = submitted["task"]["id"]
    assert submitted["task"]["status"] == "awaiting_confirmation"
    assert submitted["checklist"]["confirmed"] is False

    # Confirm and run -> triggers 1 rejection + 1 rework + 1 approval
    dispatched = engine.confirm_and_dispatch(task_id, user_notes="Proceed.")
    assert dispatched["task"]["status"] == "presented"
    sub = dispatched["subtasks"][0]
    assert sub["status"] == "presented"
    assert sub["rejection_count"] == 1
    assert "Missing 2 concrete patterns." in minister_adapter.prompts[1]

    memorials = engine.repo.list_memorials(sub["id"])
    verdicts = [m["verdict"] for m in memorials]
    assert verdicts == ["pending", "rejected", "pending", "approved"]
    assert len(engine.repo.list_costs(task_id)) == 5
    assert len(engine.repo.list_messages(task_id)) >= 4


def test_m1_rejection_threshold_escalation_and_dismissal_reassignment(tmp_path):
    cabinet_adapter = _ScriptedAdapter(
        [
            AgentResult(
                content=json.dumps(
                    {
                        "summary": "Checklist ready",
                        "items": [
                            {
                                "id": "S1",
                                "title": "Build module",
                                "position_id": "pos_m1",
                                "standard": "Must pass checks.",
                                "reports_to": "cabinet",
                            }
                        ],
                    }
                ),
                model="api/mock",
            ),
            AgentResult(
                content=json.dumps({"approved": False, "reason": "Try 1 failed"}),
                model="api/mock",
            ),
            AgentResult(
                content=json.dumps({"approved": False, "reason": "Try 2 failed"}),
                model="api/mock",
            ),
            AgentResult(
                content=json.dumps({"approved": False, "reason": "Try 3 failed"}),
                model="api/mock",
            ),
        ]
    )
    minister_adapter = _ScriptedAdapter(
        [
            AgentResult(content="bad 1", model="cli/codex"),
            AgentResult(content="bad 2", model="cli/codex"),
            AgentResult(content="bad 3", model="cli/codex"),
        ]
    )

    app = create_app(
        db_path=tmp_path / "monarch.sqlite",
        adapter_factory=lambda a: cabinet_adapter if a["id"] == "agt_cab" else minister_adapter,
    )
    client = TestClient(app)

    engine: CourtEngine = app.state.engine
    engine.repo.register_agent("Cab", "api", agent_id="agt_cab")
    engine.repo.register_agent("Codex", "cli", agent_id="agt_m1")
    engine.repo.register_agent("Gemini", "cli", agent_id="agt_m2")
    engine.repo.appoint_position("cabinet", "Lead", "monarch", "agt_cab", position_id="pos_cab")
    engine.repo.appoint_position("minister", "Code", "cabinet", "agt_m1", position_id="pos_m1")
    engine.repo.appoint_position("minister", "Backup", "cabinet", "agt_m2", position_id="pos_m2")

    res = client.post("/api/tasks", json={"edict": "Build module", "rejection_threshold": 3})
    assert res.status_code == 201
    tid = res.json()["task"]["id"]

    # Synchronous confirm mode for deterministic test assertions
    conf = client.post(f"/api/tasks/{tid}/confirm", json={"background": False})
    assert conf.status_code == 200
    assert conf.json()["task"]["status"] == "escalation_needed"
    assert conf.json()["subtasks"][0]["rejection_count"] == 3

    # Dismiss pos_m1 -> unfinished escalated task? Actually escalated is excluded or reassigned;
    # let's also test accept_as_is resolution
    resolved = client.post(f"/api/tasks/{tid}/resolve", json={"decision": "accept_as_is"})
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "presented"

    # Dismissal reassignment on an active task
    t2 = engine.repo.create_task("Pending work", position_id="pos_m1", status="in_progress")
    reassigned = client.post(
        "/api/positions/pos_m1/dismiss",
        json={"reason": "Rotating minister", "new_position_id": "pos_m2"},
    )
    assert reassigned.status_code == 200
    assert reassigned.json()["position"]["status"] == "dismissed"
    assert reassigned.json()["reassigned"][0]["id"] == t2["id"]
    assert reassigned.json()["reassigned"][0]["position_id"] == "pos_m2"


def test_async_confirm_returns_immediately_and_completes_in_background(tmp_path):
    import time

    cabinet_adapter = _ScriptedAdapter(
        [
            AgentResult(
                content=json.dumps(
                    {
                        "summary": "Checklist ready",
                        "items": [
                            {
                                "id": "S1",
                                "title": "Quick task",
                                "position_id": "pos_m1",
                                "standard": "Done",
                                "reports_to": "cabinet",
                            }
                        ],
                    }
                ),
                model="api/mock",
            ),
            AgentResult(
                content=json.dumps({"approved": True, "reason": "Good"}),
                model="api/mock",
            ),
        ]
    )
    minister_adapter = _ScriptedAdapter(
        [AgentResult(content="Completed output", model="api/mock")]
    )
    app = create_app(
        db_path=tmp_path / "monarch.sqlite",
        adapter_factory=lambda a: cabinet_adapter if a["id"] == "agt_cab" else minister_adapter,
    )
    client = TestClient(app)
    engine: CourtEngine = app.state.engine
    engine.repo.register_agent("Cab", "api", agent_id="agt_cab")
    engine.repo.register_agent("Min", "api", agent_id="agt_min")
    engine.repo.appoint_position("cabinet", "Lead", "monarch", "agt_cab", position_id="pos_cab")
    engine.repo.appoint_position("minister", "Work", "cabinet", "agt_min", position_id="pos_m1")

    tid = client.post("/api/tasks", json={"edict": "Quick task"}).json()["task"]["id"]
    res = client.post(f"/api/tasks/{tid}/confirm", json={})
    assert res.status_code == 200
    assert res.json()["background"] is True

    for _ in range(40):
        cur = client.get(f"/api/tasks/{tid}").json()["task"]
        if cur["status"] == "presented":
            break
        time.sleep(0.05)
    assert cur["status"] == "presented"
