"""Tests for capability-based routing: sub-tasks are assigned to models
based on their difficulty and required capabilities, not all to the same
model.

- Router unit tests: scoring, difficulty bonus, tie-breaking, fallback.
- Planner test: sub-tasks carry difficulty/needs and a routed model key.
- End-to-end mocked test: one easy and one hard sub-task are researched
  by different models (verified via usage records and summary labels).

All LLM and network calls are mocked; no API key and no network access
are needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from researchcrew.agents import Plan, PlanItem, planner_node
from researchcrew.graph import build_graph
from researchcrew.router import route_subtask

QUESTION = "What is the state of multi-agent systems in 2026?"

# The model pool from config.yaml: cheap DeepSeek for fact lookups,
# mid OpenAI for multilingual work, expensive GPT-4o for deep reasoning.
POOL = {
    "deepseek-chat": {
        "provider": "deepseek",
        "model": "deepseek-chat",
        "cost": 1,
        "best_for": ["fact_lookup", "general"],
    },
    "gpt-4o-mini": {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "cost": 1,
        "best_for": ["fact_lookup", "general", "multilingual"],
    },
    "gpt-4o": {
        "provider": "openai",
        "model": "gpt-4o",
        "cost": 3,
        "best_for": ["deep_reasoning", "analysis", "writing"],
    },
}

ROUTING_CONFIG = {
    "provider": "deepseek",
    "agents": {
        "planner": {"provider": "deepseek", "model": "deepseek-chat"},
        "researcher": {"provider": "deepseek", "model": "deepseek-chat"},
        "writer": {"provider": "deepseek", "model": "deepseek-chat"},
        "critic": {"provider": "deepseek", "model": "deepseek-chat"},
    },
    "models": POOL,
}


def _subtask(difficulty: str, needs: list[str]) -> dict:
    return {"difficulty": difficulty, "needs": needs}


# --- Router unit tests ------------------------------------------------------


def test_easy_fact_lookup_routes_to_cheap_model() -> None:
    """An easy lookup goes to a cheap model, not the strong one."""
    pool = {
        "deepseek-chat": {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "cost": 1,
            "best_for": ["fact_lookup", "general"],
        },
        "gpt-4o": {
            "provider": "openai",
            "model": "gpt-4o",
            "cost": 3,
            "best_for": ["fact_lookup", "deep_reasoning", "analysis"],
        },
    }
    # Cheap: 10 coverage + (3 - 1) easy bonus = 12.
    # Strong: 10 coverage + (3 - 3) easy bonus = 10.
    assert (
        route_subtask(_subtask("easy", ["fact_lookup"]), pool, "deepseek-chat")
        == "deepseek-chat"
    )


def test_hard_deep_reasoning_routes_to_strong_model() -> None:
    """A hard reasoning task goes to the strong model."""
    # Strong: 10 coverage + 3 hard bonus = 13; cheap models cover nothing.
    assert (
        route_subtask(
            _subtask("hard", ["deep_reasoning"]), POOL, "deepseek-chat"
        )
        == "gpt-4o"
    )


def test_coverage_beats_cost_for_multi_need_tasks() -> None:
    """A model covering both needs wins over one covering a single need."""
    pool = {
        "deepseek-chat": {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "cost": 1,
            "best_for": ["analysis"],
        },
        "gpt-4o": {
            "provider": "openai",
            "model": "gpt-4o",
            "cost": 3,
            "best_for": ["deep_reasoning", "analysis"],
        },
    }
    # gpt-4o: 20 coverage + 3 hard bonus = 23; deepseek: 10 + 1 = 11.
    assert (
        route_subtask(
            _subtask("hard", ["deep_reasoning", "analysis"]),
            pool,
            "deepseek-chat",
        )
        == "gpt-4o"
    )


def test_tie_break_prefers_cheaper_model() -> None:
    """On equal scores the cheaper model wins, regardless of order."""
    pool = {
        "strong": {
            "provider": "openai",
            "model": "gpt-4o",
            "cost": 3,
            "best_for": ["fact_lookup"],
        },
        "cheap": {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "cost": 1,
            "best_for": ["fact_lookup"],
        },
    }
    # Medium tasks add no bonus, so both score 10; cheaper wins.
    assert (
        route_subtask(_subtask("medium", ["fact_lookup"]), pool, "cheap")
        == "cheap"
    )


def test_no_coverage_falls_back_to_default() -> None:
    """When no model covers the needs, the default model is returned."""
    pool = {
        "deepseek-chat": {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "cost": 1,
            "best_for": ["fact_lookup", "general"],
        },
    }
    assert (
        route_subtask(_subtask("hard", ["writing"]), pool, "deepseek-chat")
        == "deepseek-chat"
    )


def test_empty_registry_falls_back_to_default() -> None:
    """An empty or missing registry means no routing happens."""
    task = _subtask("hard", ["deep_reasoning"])
    assert route_subtask(task, {}, "deepseek-chat") == "deepseek-chat"
    assert route_subtask(task, None, "deepseek-chat") == "deepseek-chat"


def test_unknown_difficulty_and_tags_are_ignored() -> None:
    """Garbage difficulty/needs degrade to medium/general, not a crash."""
    task = {"difficulty": "impossible", "needs": ["telepathy", "general"]}
    assert route_subtask(task, POOL, "deepseek-chat") == "deepseek-chat"


# --- PlanItem normalization -------------------------------------------------


def test_plan_item_normalizes_unknown_difficulty_and_needs() -> None:
    """The Planner's structured output is sanitized, never rejected."""
    item = PlanItem(
        title="T",
        query="q",
        description="d",
        difficulty="impossible",
        needs=["telepathy", "analysis"],
    )
    assert item.difficulty == "medium"
    assert item.needs == ["analysis"]

    item = PlanItem(title="T", query="q", description="d")
    assert item.difficulty == "medium"
    assert item.needs == ["general"]


# --- Planner: tags + routing ------------------------------------------------


class _PlannerFakeStructured:
    """Structured output returning one easy and one hard sub-task."""

    def invoke(self, prompt: str):  # noqa: ANN202 - mirrors the real API
        return Plan(
            subtasks=[
                PlanItem(
                    title="When was the first multi-agent system built?",
                    query="first multi-agent system history year",
                    description="Find the year of the first multi-agent system.",
                    difficulty="easy",
                    needs=["fact_lookup"],
                ),
                PlanItem(
                    title="Compare orchestration approaches",
                    query="LangGraph AutoGen multi-agent orchestration comparison",
                    description="Reason carefully about the trade-offs "
                    "between orchestration frameworks.",
                    difficulty="hard",
                    needs=["deep_reasoning", "analysis"],
                ),
            ]
        )


class _PlannerFakeLLM:
    def with_structured_output(self, schema: type) -> _PlannerFakeStructured:
        return _PlannerFakeStructured()


def test_planner_tags_and_routes_subtasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan carries difficulty/needs and a routed model per sub-task."""
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role",
        lambda *a, **k: _PlannerFakeLLM(),
    )
    result = planner_node({"question": QUESTION}, app_config=ROUTING_CONFIG)

    assert len(result["plan"]) == 2
    easy, hard = result["plan"]
    assert easy["difficulty"] == "easy"
    assert easy["needs"] == ["fact_lookup"]
    assert easy["assigned_model"] == "deepseek-chat"
    assert hard["difficulty"] == "hard"
    assert hard["needs"] == ["deep_reasoning", "analysis"]
    assert hard["assigned_model"] == "gpt-4o"


def test_planner_falls_back_without_model_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no `models:` section every sub-task gets the researcher model."""
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role",
        lambda *a, **k: _PlannerFakeLLM(),
    )
    config = {"provider": "deepseek", "agents": ROUTING_CONFIG["agents"]}
    result = planner_node({"question": QUESTION}, app_config=config)
    assert all(
        t["assigned_model"] == "deepseek-chat" for t in result["plan"]
    )


# --- End-to-end: easy and hard sub-tasks use different models --------------


class _FakeStructured:
    """Structured output for the end-to-end run."""

    def __init__(self, schema: type) -> None:
        self._schema = schema

    def invoke(self, prompt: str):  # noqa: ANN202 - mirrors the real API
        if self._schema is Plan:
            return Plan(
                subtasks=[
                    PlanItem(
                        title="When was the first multi-agent system built?",
                        query="first multi-agent system history year",
                        description="Find the year of the first multi-agent system.",
                        difficulty="easy",
                        needs=["fact_lookup"],
                    ),
                    PlanItem(
                        title="Compare orchestration approaches",
                        query="LangGraph AutoGen multi-agent orchestration",
                        description="Reason carefully about the trade-offs "
                        "between orchestration frameworks.",
                        difficulty="hard",
                        needs=["deep_reasoning", "analysis"],
                    ),
                ]
            )
        from researchcrew.agents import Critique

        return Critique(needs_revision=False, issues=[], suggestions=[])


class _FakeLLM:
    """Canned chat model tagged with its model name, so tests can tell
    which model produced a summary."""

    def __init__(self, label: str) -> None:
        self.label = label

    def invoke(self, prompt: str) -> SimpleNamespace:
        if "You are a Researcher" in prompt:
            return SimpleNamespace(
                content=f"[{self.label}] finding summary.",
                usage_metadata={"input_tokens": 100, "output_tokens": 50},
            )
        if "You are the Writer" in prompt:
            return SimpleNamespace(
                content="# Multi-agent systems in 2026\n\nMock report.\n",
                usage_metadata={"input_tokens": 200, "output_tokens": 100},
            )
        raise AssertionError(f"unexpected prompt: {prompt[:80]!r}")

    def with_structured_output(self, schema: type) -> _FakeStructured:
        return _FakeStructured(schema)


def _fake_search_web(query: str, max_results: int = 5) -> list[dict]:
    return [
        {
            "title": "Mock result one",
            "url": "https://example.com/one",
            "snippet": "First mock snippet.",
        }
    ]


def _fake_fetch_url(url: str, max_chars: int = 8000) -> str:
    return f"Mock page text fetched from {url}."


def test_end_to_end_routing_uses_different_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One easy and one hard sub-task are researched by different models."""
    monkeypatch.setattr(
        "researchcrew.llm.get_llm",
        lambda model=None, provider=None, temperature=0.0, custom_providers=None: _FakeLLM(
            f"{provider}/{model}"
        ),
    )
    monkeypatch.setattr("researchcrew.agents.search_web", _fake_search_web)
    monkeypatch.setattr("researchcrew.agents.fetch_url", _fake_fetch_url)

    graph = build_graph(config=ROUTING_CONFIG)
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

    assert len(result["findings"]) == 2
    by_id = {f["subtask_id"]: f for f in result["findings"]}
    # The easy lookup was summarized by the cheap model, the hard
    # comparison by the strong one.
    assert by_id["T1"]["summary"].startswith("[deepseek/deepseek-chat]")
    assert by_id["T2"]["summary"].startswith("[openai/gpt-4o]")
    # The usage records show the actually-used model per sub-task, so
    # the summary table reveals the split.
    researcher_models = {
        r["model"] for r in result["usage"] if r["role"] == "researcher"
    }
    assert researcher_models == {"deepseek/deepseek-chat", "openai/gpt-4o"}
    assert result["draft"].startswith("# Multi-agent systems in 2026")
