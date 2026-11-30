"""Tests for the v0.2 features: per-role model routing, handoff on
failure, and checkpoint/resume. All LLM and network calls are mocked;
no API key and no network access are needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver

from researchcrew.agents import Critique, Plan, PlanItem, planner_node
from researchcrew.graph import build_graph
from researchcrew.llm import get_llm_for_role, invoke_with_fallback

QUESTION = "What is the state of multi-agent systems in 2026?"


class _FakeStructured:
    """Stand-in for ``llm.with_structured_output(Schema)``."""

    def __init__(self, schema: type) -> None:
        self._schema = schema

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
            return Critique(needs_revision=False, issues=[], suggestions=[])
        raise AssertionError(f"unexpected structured schema: {self._schema!r}")


class _FakeLLM:
    """Canned chat model that also reports token usage."""

    def invoke(self, prompt: str) -> SimpleNamespace:
        if "You are a Researcher" in prompt:
            return SimpleNamespace(
                content="Mock finding: the evidence describes the sub-task clearly.",
                usage_metadata={"input_tokens": 120, "output_tokens": 60},
            )
        if "You are the Writer" in prompt:
            return SimpleNamespace(
                content=(
                    "# Multi-agent systems in 2026\n\n"
                    "## Summary\n\nMock report.\n\n## Sources\n\n"
                    "- https://example.com/one\n"
                ),
                usage_metadata={"input_tokens": 400, "output_tokens": 150},
            )
        raise AssertionError(f"unexpected prompt: {prompt[:80]!r}")

    def with_structured_output(self, schema: type) -> _FakeStructured:
        return _FakeStructured(schema)


class _FlakyLLM:
    """Chat model that always fails with a rate-limit error."""

    def invoke(self, prompt: str) -> SimpleNamespace:
        raise RuntimeError("Rate limit exceeded for this model (429).")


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


def _initial_state() -> dict:
    return {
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


@pytest.fixture()
def clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove env vars that would influence model resolution."""
    for name in ("LLM_PROVIDER", "LLM_MODEL", "DEEPSEEK_MODEL", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)


# --- Per-role model routing -------------------------------------------------


def test_per_role_routing_picks_different_models(
    monkeypatch: pytest.MonkeyPatch, clean_llm_env: None
) -> None:
    """Each role resolves to its own provider/model from the config."""
    seen: dict = {}

    def _record_get_llm(
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.0,
        custom_providers: dict | None = None,
    ):
        seen["provider"] = provider
        seen["model"] = model
        return object()

    monkeypatch.setattr("researchcrew.llm.get_llm", _record_get_llm)
    config = {
        "provider": "deepseek",
        "model": "",
        "agents": {
            "planner": {"provider": "deepseek", "model": "deepseek-chat"},
            "writer": {"provider": "openai", "model": "gpt-4o"},
        },
    }

    get_llm_for_role("writer", config)
    assert seen == {"provider": "openai", "model": "gpt-4o"}

    get_llm_for_role("planner", config)
    assert seen == {"provider": "deepseek", "model": "deepseek-chat"}

    # A role without its own entry falls back to the top-level defaults.
    get_llm_for_role("critic", config)
    assert seen["provider"] == "deepseek"
    assert seen["model"] == "deepseek-chat"

    # A config with no `agents:` section behaves like the old get_llm.
    get_llm_for_role("writer", {"provider": "openai"})
    assert seen["provider"] == "openai"
    assert seen["model"] == "gpt-4o-mini"  # OpenAI provider default


def test_node_uses_its_own_role_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The planner node asks for the planner role's model, not a global one."""
    roles: list[str] = []
    fake_llm = _FakeLLM()

    def _record_for_role(role: str, config=None, temperature=None):
        roles.append(role)
        return fake_llm

    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", _record_for_role
    )
    result = planner_node(
        {"question": QUESTION},
        app_config={"agents": {"planner": {"provider": "openai", "model": "gpt-4o"}}},
    )
    assert roles == ["planner"]
    assert len(result["plan"]) == 4
    # The node records its usage with the role it ran as.
    assert result["usage"][0]["role"] == "planner"
    assert result["usage"][0]["model"] == "openai/gpt-4o"
    assert result["usage"][0]["seconds"] >= 0


# --- Handoff on failure -----------------------------------------------------


def test_fallback_used_on_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rate-limit error retries the same call on the fallback model."""
    built: dict = {}
    fallback_llm = _FakeLLM()

    def _record_get_llm(
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.0,
        custom_providers: dict | None = None,
    ):
        built["provider"] = provider
        built["model"] = model
        return fallback_llm

    monkeypatch.setattr("researchcrew.llm.get_llm", _record_get_llm)
    result = invoke_with_fallback(
        _FlakyLLM(),
        lambda m: m.invoke("You are the Writer of a research team."),
        fallback={"provider": "openai", "model": "gpt-4o-mini"},
    )
    # The same prompt was re-issued to the fallback model, and its
    # result is what the caller gets back.
    assert built == {"provider": "openai", "model": "gpt-4o-mini"}
    assert result.content.startswith("# Multi-agent systems in 2026")


def test_non_retryable_error_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain error must not trigger the fallback."""

    class _BrokenLLM:
        def invoke(self, prompt: str) -> SimpleNamespace:
            raise ValueError("boom: unexpected failure")

    built: dict = {}
    monkeypatch.setattr(
        "researchcrew.llm.get_llm",
        lambda *a, **k: built.setdefault("called", True),
    )
    with pytest.raises(ValueError, match="boom"):
        invoke_with_fallback(
            _BrokenLLM(),
            lambda m: m.invoke("hello"),
            fallback={"provider": "openai", "model": "gpt-4o-mini"},
        )
    assert built == {}  # fallback was never constructed


def test_rate_limit_without_fallback_reraises() -> None:
    """Without a fallback configured, the original error surfaces."""
    with pytest.raises(RuntimeError, match="Rate limit"):
        invoke_with_fallback(
            _FlakyLLM(), lambda m: m.invoke("hello"), fallback=None
        )


# --- Checkpoint / resume ----------------------------------------------------


def test_run_can_resume_from_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run stopped before the Writer resumes and finishes from the checkpoint."""
    fake_llm = _FakeLLM()
    monkeypatch.setattr(
        "researchcrew.llm.get_llm", lambda *args, **kwargs: fake_llm
    )
    monkeypatch.setattr("researchcrew.agents.search_web", _fake_search_web)
    monkeypatch.setattr("researchcrew.agents.fetch_url", _fake_fetch_url)

    checkpointer = MemorySaver()
    thread = {"configurable": {"thread_id": "resume-test"}}

    # First run: stop right before the Writer.
    graph = build_graph(checkpointer=checkpointer, interrupt_before=["writer"])
    interrupted = graph.invoke(_initial_state(), config=thread)
    assert len(interrupted["plan"]) == 4
    assert len(interrupted["findings"]) == 4
    assert interrupted["draft"] == ""  # Writer never ran

    # Resume with a fresh graph instance sharing the same checkpointer.
    resumed_graph = build_graph(checkpointer=checkpointer)
    resumed = resumed_graph.invoke(None, config=thread)
    assert resumed["draft"].startswith("# Multi-agent systems in 2026")
    assert len(resumed["findings"]) == 4
    assert resumed["needs_revision"] is False
    # Usage from both halves of the run is in the checkpointed state.
    roles = {record["role"] for record in resumed["usage"]}
    assert {"planner", "researcher", "writer", "critic"} <= roles
