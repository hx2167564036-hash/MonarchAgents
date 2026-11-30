"""End-to-end smoke test of the full graph with a mocked LLM and no network.

The fake chat model returns canned text for free-form ``invoke`` calls and
canned :class:`Plan` / :class:`Critique` objects for structured output. The
first Critic verdict asks for a revision so the revise loop is exercised;
the second approves, so the run must terminate with ``revision_count == 1``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from researchcrew.agents import Critique, Plan, PlanItem
from researchcrew.graph import build_graph

QUESTION = "What is the state of multi-agent systems in 2026?"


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
            self._fake_llm.critique_calls += 1
            if self._fake_llm.critique_calls == 1:
                return Critique(
                    needs_revision=True,
                    issues=["The report lacks a section on evaluation."],
                    suggestions=["Add an evaluation section."],
                )
            return Critique(needs_revision=False, issues=[], suggestions=[])
        raise AssertionError(f"unexpected structured schema: {self._schema!r}")


class _FakeLLM:
    """Canned chat model: no API key, no network."""

    def __init__(self) -> None:
        self.critique_calls = 0

    def invoke(self, prompt: str) -> SimpleNamespace:
        if "You are a Researcher" in prompt:
            return SimpleNamespace(
                content=(
                    "Mock finding: the evidence describes the sub-task "
                    "clearly and cites two sources."
                )
            )
        if "You are the Writer" in prompt:
            return SimpleNamespace(
                content=(
                    "# Multi-agent systems in 2026\n\n"
                    "## Summary\n\n"
                    "Mock report: four sub-tasks were researched and "
                    "synthesized into this report.\n\n"
                    "## Findings\n\n"
                    "Mock findings section.\n\n"
                    "## Sources\n\n"
                    "- https://example.com/one\n"
                    "- https://example.com/two\n"
                )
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


@pytest.fixture()
def mocked_pipeline(monkeypatch: pytest.MonkeyPatch) -> _FakeLLM:
    """Replace the LLM and the network tools with fakes.

    The nodes resolve their model through ``get_llm_for_role`` (in
    ``researchcrew.llm``), which calls the module-level ``get_llm`` — so
    patching ``researchcrew.llm.get_llm`` intercepts every role. One
    shared fake instance is returned by every call so the Critic's call
    count (first verdict: revise, second: approve) is tracked across
    nodes.
    """
    fake_llm = _FakeLLM()
    monkeypatch.setattr(
        "researchcrew.llm.get_llm", lambda *args, **kwargs: fake_llm
    )
    monkeypatch.setattr("researchcrew.agents.search_web", _fake_search_web)
    monkeypatch.setattr("researchcrew.agents.fetch_url", _fake_fetch_url)
    return fake_llm


def test_end_to_end_mocked_graph(mocked_pipeline: _FakeLLM) -> None:
    graph = build_graph()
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
        }
    )

    # Planner produced 4 sub-tasks.
    assert len(result["plan"]) == 4
    assert [t["id"] for t in result["plan"]] == ["T1", "T2", "T3", "T4"]

    # One finding per sub-task, collected from the parallel researchers.
    assert len(result["findings"]) == 4
    assert {f["subtask_id"] for f in result["findings"]} == {
        "T1",
        "T2",
        "T3",
        "T4",
    }
    assert all(f["summary"].startswith("Mock finding") for f in result["findings"])
    assert all(f["sources"] for f in result["findings"])

    # Writer produced a Markdown draft.
    assert result["draft"].startswith("# Multi-agent systems in 2026")
    assert "## Sources" in result["draft"]

    # Critic asked for one revision, then approved: budget respected.
    assert result["revision_count"] == 1
    assert result["needs_revision"] is False


def test_revision_budget_is_respected(mocked_pipeline: _FakeLLM) -> None:
    """With max_revisions=0 the run must end after the first critique."""
    graph = build_graph()
    result = graph.invoke(
        {
            "question": QUESTION,
            "plan": [],
            "findings": [],
            "draft": "",
            "critique": "",
            "needs_revision": False,
            "revision_count": 0,
            "max_revisions": 0,
            "usage": [],
        }
    )
    assert result["revision_count"] == 0
    assert result["needs_revision"] is False
    assert result["draft"].startswith("# Multi-agent systems in 2026")
