"""Dispatch context injection: a minister's prompt must carry the
authoritative context (the Monarch's original edict, the confirmed plan
with scope boundaries, and the Monarch's confirmation notes) so a bare
one-line task title can no longer send the minister off chasing a
same-named product or project found elsewhere."""

from __future__ import annotations

import json

from monarchagents.adapters import AgentResult
from monarchagents.core import CourtEngine


class _ScriptedAdapter:
    """Deterministic fake adapter returning scripted responses in sequence."""

    def __init__(self, responses: list[AgentResult]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def dispatch(self, prompt: str, *, cwd=None, timeout=180) -> AgentResult:  # noqa: ARG002
        self.prompts.append(prompt)
        return self._responses.pop(0)


def _approve(reason: str = "Meets standard.") -> AgentResult:
    return AgentResult(
        content=json.dumps({"approved": True, "reason": reason}),
        model="api/mock",
    )


def _appoint_court(engine: CourtEngine) -> None:
    engine.repo.register_agent(
        "Cabinet API", "api", {"provider": "deepseek"}, agent_id="agt_cabinet"
    )
    engine.repo.register_agent(
        "Claude Code", "cli", {"cli_kind": "claude_code"}, agent_id="agt_claude"
    )
    engine.repo.register_agent(
        "Codex", "cli", {"cli_kind": "codex"}, agent_id="agt_codex"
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
        position_id="pos_research",
    )
    engine.repo.appoint_position(
        "minister",
        "Implementation",
        reports_to="cabinet",
        agent_id="agt_codex",
        position_id="pos_build",
    )


def test_dispatch_prompt_carries_authoritative_context(tmp_path):
    edict = (
        "Prepare a launch brief for MonarchAgents, our own court-style "
        "multi-agent desktop app — not any other product of the same name."
    )
    cabinet_adapter = _ScriptedAdapter(
        [
            AgentResult(
                content=json.dumps(
                    {
                        "summary": "Two-part brief.",
                        "items": [
                            {
                                "id": "S1",
                                "title": "Summarize what MonarchAgents is",
                                "position_id": "pos_research",
                                "standard": "Grounded only in the edict.",
                                "reports_to": "cabinet",
                            },
                            {
                                "id": "S2",
                                "title": "Draft the launch announcement",
                                "position_id": "pos_build",
                                "standard": "One page, no invented features.",
                                "reports_to": "cabinet",
                            },
                        ],
                    }
                ),
                model="api/mock",
            ),
            _approve(),
            _approve(),
        ]
    )
    research_adapter = _ScriptedAdapter(
        [AgentResult(content="Summary done.", model="cli/claude_code")]
    )
    build_adapter = _ScriptedAdapter(
        [AgentResult(content="Draft done.", model="cli/codex")]
    )
    by_agent = {
        "agt_cabinet": cabinet_adapter,
        "agt_claude": research_adapter,
        "agt_codex": build_adapter,
    }
    engine = CourtEngine(
        tmp_path / "monarch.sqlite",
        adapter_factory=lambda agent: by_agent[agent["id"]],
    )
    _appoint_court(engine)

    submitted = engine.submit_edict(edict)
    dispatched = engine.confirm_and_dispatch(
        submitted["task"]["id"], user_notes="Proceed carefully."
    )
    assert dispatched["task"]["status"] == "presented"

    prompt = research_adapter.prompts[0]
    # The authoritative definition: the Monarch's original edict, verbatim.
    assert "Authoritative context from the Cabinet" in prompt
    assert f"Overall edict: {edict}" in prompt
    # The whole confirmed plan, so boundaries are visible...
    assert "Confirmed plan:" in prompt
    assert "Draft the launch announcement" in prompt
    # ...with this minister's own item marked, and only there.
    assert (
        "- Summarize what MonarchAgents is "
        "(assigned to position pos_research) <- your assignment"
    ) in prompt
    assert prompt.count("<- your assignment") == 1
    # The Monarch's confirmation notes ride along.
    assert "Monarch's confirmation notes: Proceed carefully." in prompt
    # The pre-existing prompt lines are unchanged.
    assert "Position scope: Research & synthesis" in prompt
    assert "Task: Summarize what MonarchAgents is" in prompt
    assert "Acceptance standard: Grounded only in the edict." in prompt

    other = build_adapter.prompts[0]
    assert f"Overall edict: {edict}" in other
    assert (
        "- Draft the launch announcement "
        "(assigned to position pos_build) <- your assignment"
    ) in other
    assert other.count("<- your assignment") == 1


def test_dispatch_without_checklist_still_works_and_stays_lean(tmp_path):
    cabinet_adapter = _ScriptedAdapter([_approve()])
    minister_adapter = _ScriptedAdapter(
        [AgentResult(content="Done.", model="cli/claude_code")]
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
    parent = engine.repo.create_task("Parent edict text", status="in_progress")
    subtask = engine.repo.create_task(
        "Do the thing",
        parent_id=parent["id"],
        position_id="pos_minister",
        status="dispatched",
    )

    result = engine._execute_and_accept_subtask(
        parent_task_id=parent["id"], subtask=subtask, standard="Must be good."
    )
    assert result["status"] == "presented"

    prompt = minister_adapter.prompts[0]
    # The parent edict is still injected (it needs no checklist)...
    assert "Overall edict: Parent edict text" in prompt
    # ...but no plan or notes sections appear when none are on record.
    assert "Confirmed plan:" not in prompt
    assert "confirmation notes" not in prompt
    # And the legacy prompt lines are intact.
    assert "Task: Do the thing\nAcceptance standard: Must be good." in prompt


def test_dispatch_context_empty_when_parent_missing(tmp_path):
    engine = CourtEngine(tmp_path / "monarch.sqlite")
    context = engine._build_dispatch_context(
        "tsk_missing", {"edict": "anything", "position_id": "pos_x"}
    )
    assert context == ""
