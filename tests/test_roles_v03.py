"""Tests for v0.3 optional roles: Fact-checker and Translator."""

from __future__ import annotations

from types import SimpleNamespace

from researchcrew.agents import Critique, FactCheckResult, Plan, PlanItem
from researchcrew.graph import build_graph
from researchcrew.llm import ROLES, resolve_role_model


def test_roles_include_fact_checker_and_translator():
    assert "fact_checker" in ROLES
    assert "translator" in ROLES

    cfg = {
        "provider": "deepseek",
        "agents": {
            "fact_checker": {"provider": "openai", "model": "gpt-4o"},
            "translator": {"provider": "openai", "model": "gpt-4o-mini"},
        },
    }
    assert resolve_role_model("fact_checker", cfg) == ("openai", "gpt-4o")
    assert resolve_role_model("translator", cfg) == ("openai", "gpt-4o-mini")


def test_full_graph_with_fact_checker_and_translator(monkeypatch):
    seen_prompts: list[str] = []

    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, prompt):
            seen_prompts.append(prompt)
            if self._schema is Plan:
                return Plan(
                    subtasks=[
                        PlanItem(
                            title="Overview",
                            query="overview",
                            description="Overview.",
                            difficulty="easy",
                            needs=["fact_lookup"],
                        )
                    ]
                )
            if self._schema is FactCheckResult:
                return FactCheckResult(
                    verified_claims=["Claim A is supported."],
                    unsupported_claims=["Claim B lacks a source."],
                    summary="1 unsupported claim flagged.",
                )
            return Critique(needs_revision=False, feedback="Approved.", escalate_writer=False)

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

        def invoke(self, prompt):
            seen_prompts.append(prompt)
            if "Translate" in prompt:
                return SimpleNamespace(
                    content="# 中文报告\n\n已翻译。",
                    usage_metadata={"input_tokens": 40, "output_tokens": 20},
                )
            return SimpleNamespace(
                content="# English Draft\n\nSummary.",
                usage_metadata={"input_tokens": 80, "output_tokens": 40},
            )

    monkeypatch.setattr("researchcrew.agents.get_llm_for_role", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr("researchcrew.agents.get_llm_by_key", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr(
        "researchcrew.agents.search_web",
        lambda q, **k: [{"title": "Doc", "url": "https://example.com", "snippet": "Text"}],
    )
    monkeypatch.setattr("researchcrew.agents.fetch_url", lambda u, **k: "Page.")

    graph = build_graph(config={"fact_check": True, "target_language": "Chinese"})
    result = graph.invoke(
        {
            "question": "Test question?",
            "plan": [],
            "findings": [],
            "draft": "",
            "critique": "",
            "needs_revision": False,
            "revision_count": 0,
            "max_revisions": 1,
            "usage": [],
            "escalations": [],
            "escalate_writer": False,
        }
    )

    assert "Claim B lacks a source." in result["fact_check"]
    assert "# 中文报告" in result["draft"]
    roles_used = [r["role"] for r in result["usage"]]
    assert "fact_checker" in roles_used
    assert "translator" in roles_used
    # Critic prompt received the fact-checker report
    assert any("Fact-checker report:" in p for p in seen_prompts)
