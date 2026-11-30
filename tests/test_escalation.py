"""Tests for proactive escalation: an agent that judges its own step
needs a stronger model can hand it off to the escalation model.

- Researcher: after the first summary, a structured judgment decides
  whether the evidence was too thin, contradictory, or complex; if so
  the summary is redone by the escalation model (once per sub-task).
- Writer: the Critic can ask for the next revision to be written by a
  stronger model; once escalated, later revisions keep using it.

All LLM and network calls are mocked; no API key and no network access
are needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from researchcrew.agents import (
    Critique,
    EscalationJudgment,
    Plan,
    PlanItem,
    critic_node,
    researcher_node,
    writer_node,
)
from researchcrew.graph import build_graph

QUESTION = "What is the state of multi-agent systems in 2026?"

ESCALATION_CONFIG = {
    "provider": "deepseek",
    "agents": {
        "researcher": {"provider": "deepseek", "model": "deepseek-chat"},
        "writer": {"provider": "deepseek", "model": "deepseek-chat"},
        "critic": {"provider": "deepseek", "model": "deepseek-chat"},
    },
    "escalation": {"provider": "openai", "model": "gpt-4o-mini"},
}

# Same shape as ESCALATION_CONFIG but with the escalation section removed.
NO_ESCALATION_CONFIG = {
    "provider": "deepseek",
    "agents": {
        "researcher": {"provider": "deepseek", "model": "deepseek-chat"},
    },
}


class _FakeStructured:
    """Stand-in for ``llm.with_structured_output(Schema)``."""

    def __init__(self, schema: type, fake_llm: "_FakeLLM") -> None:
        self._schema = schema
        self._fake_llm = fake_llm

    def invoke(self, prompt: str):  # noqa: ANN202 - mirrors the real API
        if self._schema is Plan:
            return Plan(
                subtasks=[
                    PlanItem(
                        title="Definition and core ideas",
                        query="multi-agent systems definition",
                        description="Define multi-agent systems and their core ideas.",
                    ),
                    PlanItem(
                        title="Orchestration frameworks",
                        query="LangGraph AutoGen multi-agent orchestration",
                        description="Compare orchestration frameworks.",
                    ),
                    PlanItem(
                        title="Evaluation",
                        query="multi-agent system evaluation benchmarks",
                        description="How multi-agent systems are evaluated.",
                    ),
                    PlanItem(
                        title="Open challenges",
                        query="multi-agent systems open challenges 2026",
                        description="Open challenges and research directions.",
                    ),
                ]
            )
        if self._schema is Critique:
            return self._fake_llm.critique
        if self._schema is EscalationJudgment:
            self._fake_llm.judgment_calls += 1
            return EscalationJudgment(
                needs_stronger_model=self._fake_llm.judgment_says_yes,
                reason="The evidence is thin on this sub-task.",
            )
        raise AssertionError(f"unexpected structured schema: {self._schema!r}")


class _FakeLLM:
    """Canned chat model tagged with its label, so tests can tell which
    model produced a summary or a draft."""

    def __init__(
        self,
        label: str,
        *,
        judgment_says_yes: bool = False,
        critique: Critique | None = None,
    ) -> None:
        self.label = label
        self.judgment_says_yes = judgment_says_yes
        self.judgment_calls = 0
        self.critique = critique or Critique(
            needs_revision=False, issues=[], suggestions=[]
        )

    def invoke(self, prompt: str) -> SimpleNamespace:
        if "You are a Researcher" in prompt:
            return SimpleNamespace(
                content=f"[{self.label}] finding summary.",
                usage_metadata={"input_tokens": 100, "output_tokens": 50},
            )
        if "You are the Writer" in prompt:
            return SimpleNamespace(
                content=f"[{self.label}] draft report.",
                usage_metadata={"input_tokens": 200, "output_tokens": 100},
            )
        raise AssertionError(f"unexpected prompt: {prompt[:80]!r}")

    def with_structured_output(self, schema: type) -> _FakeStructured:
        return _FakeStructured(schema, self)


def _fake_search_web(query: str, max_results: int = 5) -> list[dict]:
    return [
        {
            "title": "Mock result one",
            "url": "https://example.com/one",
            "snippet": "First mock snippet.",
        },
        {
            "title": "Mock result two",
            "url": "https://example.com/two",
            "snippet": "Second mock snippet.",
        },
    ]


def _fake_fetch_url(url: str, max_chars: int = 8000) -> str:
    return f"Mock page text fetched from {url}."


def _researcher_state(
    subtask_id: str = "T1", escalations: list[str] | None = None
) -> dict:
    return {
        "question": QUESTION,
        "subtask": {
            "id": subtask_id,
            "title": "Definition and core ideas",
            "query": "multi-agent systems definition",
            "description": "Define multi-agent systems and their core ideas.",
        },
        "escalations": list(escalations or []),
    }


def _findings() -> list[dict]:
    return [
        {
            "subtask_id": "T1",
            "subtask_title": "Definition and core ideas",
            "summary": "Mock finding.",
            "sources": ["https://example.com/one"],
        }
    ]


@pytest.fixture()
def mocked_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the web search / fetch tools with fakes."""
    monkeypatch.setattr("researchcrew.agents.search_web", _fake_search_web)
    monkeypatch.setattr("researchcrew.agents.fetch_url", _fake_fetch_url)


# --- Researcher escalation --------------------------------------------------


def test_researcher_escalates_when_judgment_says_yes(
    monkeypatch: pytest.MonkeyPatch, mocked_network: None
) -> None:
    """Judgment "yes" -> the finding comes from the escalation model."""
    normal_llm = _FakeLLM("normal", judgment_says_yes=True)
    escalation_llm = _FakeLLM("escalation")
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: normal_llm
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_escalation_llm", lambda *a, **k: escalation_llm
    )

    result = researcher_node(_researcher_state(), app_config=ESCALATION_CONFIG)

    assert result["findings"][0]["summary"].startswith("[escalation]")
    assert result["escalations"] == ["researcher:T1"]
    assert normal_llm.judgment_calls == 1
    # Both models recorded: first summary + judgment on the role model,
    # the redo on the escalation model.
    assert len(result["usage"]) == 3
    assert {r["model"] for r in result["usage"]} == {
        "deepseek/deepseek-chat",
        "openai/gpt-4o-mini",
    }
    redo = result["usage"][-1]
    assert redo["model"] == "openai/gpt-4o-mini"
    assert redo["input_tokens"] == 100
    assert redo["output_tokens"] == 50


def test_researcher_keeps_first_summary_when_judgment_says_no(
    monkeypatch: pytest.MonkeyPatch, mocked_network: None
) -> None:
    """Judgment "no" -> the first summary stands, no escalation recorded."""
    normal_llm = _FakeLLM("normal", judgment_says_yes=False)
    escalation_llm = _FakeLLM("escalation")
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: normal_llm
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_escalation_llm", lambda *a, **k: escalation_llm
    )

    result = researcher_node(_researcher_state(), app_config=ESCALATION_CONFIG)

    assert result["findings"][0]["summary"].startswith("[normal]")
    assert "escalations" not in result
    assert normal_llm.judgment_calls == 1
    # Summary + judgment, both on the role model.
    assert len(result["usage"]) == 2
    assert {r["model"] for r in result["usage"]} == {"deepseek/deepseek-chat"}


def test_researcher_makes_no_judgment_call_without_escalation_config(
    monkeypatch: pytest.MonkeyPatch, mocked_network: None
) -> None:
    """With no escalation model configured, no extra call is made."""
    normal_llm = _FakeLLM("normal", judgment_says_yes=True)
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: normal_llm
    )
    # get_escalation_llm is NOT patched: the real one returns None for a
    # config without an `escalation:` section.

    result = researcher_node(_researcher_state(), app_config=NO_ESCALATION_CONFIG)

    assert result["findings"][0]["summary"].startswith("[normal]")
    assert "escalations" not in result
    assert normal_llm.judgment_calls == 0
    assert len(result["usage"]) == 1  # only the first summary


def test_researcher_does_not_escalate_twice_for_same_subtask(
    monkeypatch: pytest.MonkeyPatch, mocked_network: None
) -> None:
    """A sub-task that already escalated is never judged again."""
    normal_llm = _FakeLLM("normal", judgment_says_yes=True)

    def _must_not_be_called(*args, **kwargs):  # noqa: ANN202, ANN001
        raise AssertionError("get_escalation_llm must not be called")

    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: normal_llm
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_escalation_llm", _must_not_be_called
    )

    result = researcher_node(
        _researcher_state(escalations=["researcher:T1"]),
        app_config=ESCALATION_CONFIG,
    )

    assert result["findings"][0]["summary"].startswith("[normal]")
    assert "escalations" not in result
    assert normal_llm.judgment_calls == 0
    assert len(result["usage"]) == 1


# --- Writer escalation via the Critic ---------------------------------------


def test_critic_escalate_writer_then_writer_uses_escalation_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Critic asks for a stronger writer -> the revision uses it."""
    critic_llm = _FakeLLM(
        "normal",
        critique=Critique(
            needs_revision=True,
            issues=["The report misses the evaluation angle entirely."],
            suggestions=["Add an evaluation section."],
            escalate_writer=True,
        ),
    )
    normal_llm = _FakeLLM("normal")
    escalation_llm = _FakeLLM("escalation")
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role",
        lambda role, *a, **k: critic_llm if role == "critic" else normal_llm,
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_escalation_llm", lambda *a, **k: escalation_llm
    )

    critique_update = critic_node(
        {
            "question": QUESTION,
            "findings": _findings(),
            "draft": "[normal] draft report.",
            "revision_count": 0,
            "max_revisions": 2,
        },
        app_config=ESCALATION_CONFIG,
    )
    assert critique_update["needs_revision"] is True
    assert critique_update["escalate_writer"] is True

    writer_update = writer_node(
        {
            "question": QUESTION,
            "findings": _findings(),
            "draft": "",
            "critique": critique_update["critique"],
            "escalations": [],
            "escalate_writer": True,
        },
        app_config=ESCALATION_CONFIG,
    )
    assert writer_update["draft"].startswith("[escalation]")
    assert writer_update["escalations"] == ["writer"]
    assert writer_update["escalate_writer"] is False
    assert writer_update["usage"][0]["model"] == "openai/gpt-4o-mini"


def test_writer_keeps_escalation_model_after_first_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once escalated, later revisions keep the escalation model."""
    normal_llm = _FakeLLM("normal")
    escalation_llm = _FakeLLM("escalation")
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: normal_llm
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_escalation_llm", lambda *a, **k: escalation_llm
    )

    writer_update = writer_node(
        {
            "question": QUESTION,
            "findings": _findings(),
            "draft": "[escalation] draft report.",
            "critique": "- Issue: still thin on evaluation.",
            "escalations": ["writer"],
            "escalate_writer": False,
        },
        app_config=ESCALATION_CONFIG,
    )
    assert writer_update["draft"].startswith("[escalation]")
    # The "writer" key is already recorded; it must not be duplicated.
    assert "escalations" not in writer_update
    assert writer_update["usage"][0]["model"] == "openai/gpt-4o-mini"


def test_critic_escalate_writer_is_dropped_when_no_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Critic that approves the draft cannot leave a stale flag behind."""
    normal_llm = _FakeLLM(
        "normal",
        critique=Critique(
            needs_revision=False, issues=[], suggestions=[], escalate_writer=True
        ),
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: normal_llm
    )
    update = critic_node(
        {
            "question": QUESTION,
            "findings": _findings(),
            "draft": "[normal] draft report.",
            "revision_count": 0,
            "max_revisions": 2,
        },
        app_config=ESCALATION_CONFIG,
    )
    assert update["needs_revision"] is False
    assert update["escalate_writer"] is False


# --- End-to-end: escalation inside the graph --------------------------------


def test_end_to_end_with_researcher_escalation(
    monkeypatch: pytest.MonkeyPatch, mocked_network: None
) -> None:
    """Full graph run: every researcher escalates, findings come from the
    stronger model, and the escalation keys accumulate in state."""
    normal_llm = _FakeLLM("normal", judgment_says_yes=True)
    escalation_llm = _FakeLLM("escalation")
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: normal_llm
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_escalation_llm", lambda *a, **k: escalation_llm
    )

    graph = build_graph(config=ESCALATION_CONFIG)
    result = graph.invoke(
        {
            "question": QUESTION,
            "plan": [],
            "findings": [],
            "draft": "",
            "critique": "",
            "needs_revision": False,
            "revision_count": 0,
            "max_revisions": 2,
            "usage": [],
            "escalations": [],
            "escalate_writer": False,
        }
    )

    assert len(result["findings"]) == 4
    assert all(
        f["summary"].startswith("[escalation]") for f in result["findings"]
    )
    assert set(result["escalations"]) == {
        "researcher:T1",
        "researcher:T2",
        "researcher:T3",
        "researcher:T4",
    }
    # Escalation calls are recorded with the escalation model's name.
    escalation_records = [
        r
        for r in result["usage"]
        if r["model"] == "openai/gpt-4o-mini" and r["role"] == "researcher"
    ]
    assert len(escalation_records) == 4
    # The draft itself was written by the normal writer (no escalation
    # was requested for it).
    assert result["draft"].startswith("[normal]")
