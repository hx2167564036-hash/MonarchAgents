"""Tests for run modes: eco / balanced / quality token presets.

- modes.py unit tests: preset values, unknown mode, model overrides.
- apply_mode tests: the preset rewrites a loaded config dict.
- CLI test: ``main --mode eco`` passes the eco preset into the graph.
- End-to-end mocked tests: eco caps sub-tasks at 3 and revisions at 1;
  quality allows up to 3 revision rounds.

All LLM and network calls are mocked; no API key and no network access
are needed.
"""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import pytest

from researchcrew.agents import Critique, EscalationJudgment, Plan, PlanItem
from researchcrew.graph import build_graph
from researchcrew.main import apply_mode, main
from researchcrew.modes import MODE_NAMES, get_mode, resolve_model_overrides

QUESTION = "What is the state of multi-agent systems in 2026?"

# The model pool from config.yaml: cheap DeepSeek, mid OpenAI, strong GPT-4o.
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

AGENTS_ALL_DEEPSEEK = {
    "planner": {"provider": "deepseek", "model": "deepseek-chat"},
    "researcher": {"provider": "deepseek", "model": "deepseek-chat"},
    "writer": {"provider": "deepseek", "model": "deepseek-chat"},
    "critic": {"provider": "deepseek", "model": "deepseek-chat"},
}


def _base_config() -> dict:
    return {
        "provider": "deepseek",
        "model": "",
        "agents": copy.deepcopy(AGENTS_ALL_DEEPSEEK),
        "models": copy.deepcopy(POOL),
        "fallback": {"provider": "openai", "model": "gpt-4o-mini"},
        "escalation": {"provider": "openai", "model": "gpt-4o-mini"},
        "search": {"max_results": 5, "fetch_top_n": 3, "fetch_max_chars": 4000},
    }


@pytest.fixture()
def clean_search_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """apply_mode writes the search settings to the environment; keep
    those writes inside each test so other tests see the defaults."""
    for var in (
        "SEARCH_MAX_RESULTS",
        "SEARCH_FETCH_TOP_N",
        "SEARCH_FETCH_MAX_CHARS",
    ):
        monkeypatch.delenv(var, raising=False)


# --- modes.py unit tests ----------------------------------------------------


def test_mode_names_and_preset_values() -> None:
    """Each mode carries the documented preset values."""
    assert MODE_NAMES == ["eco", "balanced", "quality"]
    eco = get_mode("eco")
    assert eco["chinese_name"] == "省钱模式"
    assert eco["max_revisions"] == 1
    assert eco["max_subtasks"] == 3
    assert eco["search_max_results"] == 3
    assert eco["search_fetch_top_n"] == 1
    assert eco["search_fetch_max_chars"] == 2000
    assert eco["escalation"] is False
    assert eco["routing"] is False
    assert eco["model_policy"] == "cheapest"

    balanced = get_mode("balanced")
    assert balanced["chinese_name"] == "均衡模式"
    assert balanced["max_revisions"] == 2
    assert balanced["max_subtasks"] == 5
    assert balanced["search_max_results"] == 5
    assert balanced["search_fetch_top_n"] == 3
    assert balanced["search_fetch_max_chars"] == 4000
    assert balanced["escalation"] is True
    assert balanced["routing"] is True
    assert balanced["model_policy"] == "configured"

    quality = get_mode("quality")
    assert quality["chinese_name"] == "质量模式"
    assert quality["max_revisions"] == 3
    assert quality["max_subtasks"] == 5
    assert quality["search_max_results"] == 8
    assert quality["search_fetch_top_n"] == 5
    assert quality["search_fetch_max_chars"] == 8000
    assert quality["escalation"] is True
    assert quality["routing"] is True
    assert quality["model_policy"] == "strongest"


def test_unknown_mode_raises_value_error() -> None:
    """An unknown mode names the available modes instead of failing oddly."""
    with pytest.raises(ValueError, match="eco.*balanced.*quality"):
        get_mode("turbo")


def test_resolve_cheapest_applies_to_all_roles() -> None:
    """Eco: the cheapest pool model is applied to all four roles."""
    overrides = resolve_model_overrides("cheapest", POOL, AGENTS_ALL_DEEPSEEK)
    assert set(overrides) == {"planner", "researcher", "writer", "critic"}
    # deepseek-chat is the first cost-1 model in pool order.
    assert overrides["writer"] == {
        "provider": "deepseek",
        "model": "deepseek-chat",
    }
    assert overrides["planner"] == overrides["writer"]


def test_resolve_strongest_applies_to_writer_and_critic_only() -> None:
    """Quality: only writer and critic move to the strongest model."""
    overrides = resolve_model_overrides("strongest", POOL, AGENTS_ALL_DEEPSEEK)
    assert set(overrides) == {"writer", "critic"}
    assert overrides["writer"] == {"provider": "openai", "model": "gpt-4o"}
    assert overrides["critic"] == {"provider": "openai", "model": "gpt-4o"}


def test_resolve_configured_returns_no_overrides() -> None:
    """Balanced: the configured per-role models are used as-is."""
    assert resolve_model_overrides("configured", POOL, AGENTS_ALL_DEEPSEEK) == {}


def test_resolve_empty_pool_returns_no_overrides() -> None:
    """No pool, no overrides — never a crash."""
    assert resolve_model_overrides("cheapest", {}, AGENTS_ALL_DEEPSEEK) == {}
    assert resolve_model_overrides("strongest", None, AGENTS_ALL_DEEPSEEK) == {}


def test_resolve_cheapest_tie_break_is_pool_order() -> None:
    """Two equally cheap models: the first in pool order wins."""
    pool = {
        "first-cheap": {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "cost": 1,
            "best_for": ["general"],
        },
        "second-cheap": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "cost": 1,
            "best_for": ["general"],
        },
    }
    overrides = resolve_model_overrides("cheapest", pool, AGENTS_ALL_DEEPSEEK)
    assert overrides["planner"] == {
        "provider": "deepseek",
        "model": "deepseek-chat",
    }


def test_resolve_skips_incomplete_pool_entries() -> None:
    """Pool entries without provider/model are ignored, not fatal."""
    pool = {
        "broken": {"cost": 1, "best_for": ["general"]},
        "good": {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "cost": 1,
            "best_for": ["general"],
        },
    }
    overrides = resolve_model_overrides("cheapest", pool, AGENTS_ALL_DEEPSEEK)
    assert overrides["planner"] == {
        "provider": "deepseek",
        "model": "deepseek-chat",
    }


# --- apply_mode -------------------------------------------------------------


def test_apply_mode_eco(clean_search_env: None) -> None:
    """Eco rewrites the config: 1 revision, 3 sub-tasks, no escalation,
    no routing, cheapest model everywhere, shallow search."""
    config = _base_config()
    mode = apply_mode(config, "eco")
    assert mode["chinese_name"] == "省钱模式"
    assert config["max_revisions"] == 1
    assert config["max_subtasks"] == 3
    assert "escalation" not in config
    assert "models" not in config
    assert all(
        role_cfg == {"provider": "deepseek", "model": "deepseek-chat"}
        for role_cfg in config["agents"].values()
    )
    assert os.environ["SEARCH_MAX_RESULTS"] == "3"
    assert os.environ["SEARCH_FETCH_TOP_N"] == "1"
    assert os.environ["SEARCH_FETCH_MAX_CHARS"] == "2000"


def test_apply_mode_balanced_keeps_config(clean_search_env: None) -> None:
    """Balanced leaves the config's models, escalation and routing alone."""
    config = _base_config()
    apply_mode(config, "balanced")
    assert config["max_revisions"] == 2
    assert config["max_subtasks"] == 5
    assert "escalation" in config
    assert "models" in config
    assert config["agents"] == AGENTS_ALL_DEEPSEEK
    assert os.environ["SEARCH_MAX_RESULTS"] == "5"
    assert os.environ["SEARCH_FETCH_TOP_N"] == "3"
    assert os.environ["SEARCH_FETCH_MAX_CHARS"] == "4000"


def test_apply_mode_quality_upgrades_writer_and_critic(
    clean_search_env: None,
) -> None:
    """Quality: writer/critic move to the strongest model; planner and
    researcher keep their configured models; escalation stays on."""
    config = _base_config()
    apply_mode(config, "quality")
    assert config["max_revisions"] == 3
    assert config["max_subtasks"] == 5
    assert "escalation" in config
    assert "models" in config
    assert config["agents"]["writer"] == {
        "provider": "openai",
        "model": "gpt-4o",
    }
    assert config["agents"]["critic"] == {
        "provider": "openai",
        "model": "gpt-4o",
    }
    assert config["agents"]["planner"] == {
        "provider": "deepseek",
        "model": "deepseek-chat",
    }
    assert config["agents"]["researcher"] == {
        "provider": "deepseek",
        "model": "deepseek-chat",
    }
    assert os.environ["SEARCH_MAX_RESULTS"] == "8"
    assert os.environ["SEARCH_FETCH_TOP_N"] == "5"
    assert os.environ["SEARCH_FETCH_MAX_CHARS"] == "8000"


# --- CLI: main --mode eco ---------------------------------------------------


class _FakeSnapshot:
    def __init__(self, values: dict) -> None:
        self.values = values


class _FakeGraph:
    """A graph that runs one planner step and one approving critique."""

    def stream(self, input_state, config=None, stream_mode=None):  # noqa: ANN001, ANN202
        yield {"planner": {"plan": [], "usage": []}}
        yield {
            "critic": {
                "critique": "",
                "needs_revision": False,
                "revision_count": 0,
                "usage": [],
            }
        }

    def get_state(self, config):  # noqa: ANN001, ANN202
        return _FakeSnapshot({"draft": "# Mock report\n", "usage": []})


class _FakeSaver:
    """Stand-in for SqliteSaver: no checkpoint file is created."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    @classmethod
    def from_conn_string(cls, *args: object, **kwargs: object) -> "_FakeSaver":
        return cls()

    def __enter__(self) -> "_FakeSaver":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def test_main_eco_mode_passes_preset_to_graph(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture,
) -> None:
    """``main --mode eco`` hands the graph a config with 1 revision, no
    escalation, no routing, and the cheapest model on every role."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "provider: deepseek\n"
        "agents:\n"
        "  planner: {provider: deepseek, model: deepseek-chat}\n"
        "  researcher: {provider: deepseek, model: deepseek-chat}\n"
        "  writer: {provider: deepseek, model: deepseek-chat}\n"
        "  critic: {provider: deepseek, model: deepseek-chat}\n"
        "models:\n"
        "  deepseek-chat:\n"
        "    provider: deepseek\n"
        "    model: deepseek-chat\n"
        "    cost: 1\n"
        "    best_for: [fact_lookup, general]\n"
        "  gpt-4o:\n"
        "    provider: openai\n"
        "    model: gpt-4o\n"
        "    cost: 3\n"
        "    best_for: [deep_reasoning, analysis, writing]\n"
        "escalation: {provider: openai, model: gpt-4o-mini}\n"
        "fallback: {provider: openai, model: gpt-4o-mini}\n",
        encoding="utf-8",
    )
    captured: dict = {}

    def _capture_build_graph(*, config=None, checkpointer=None, **kwargs):  # noqa: ANN001, ANN202
        captured["config"] = config
        return _FakeGraph()

    monkeypatch.setattr("researchcrew.main.build_graph", _capture_build_graph)
    monkeypatch.setattr("researchcrew.main.SqliteSaver", _FakeSaver)
    for var in (
        "SEARCH_MAX_RESULTS",
        "SEARCH_FETCH_TOP_N",
        "SEARCH_FETCH_MAX_CHARS",
    ):
        monkeypatch.delenv(var, raising=False)

    output_path = tmp_path / "report.md"
    assert (
        main(
            [
                QUESTION,
                "--config",
                str(config_path),
                "--mode",
                "eco",
                "-o",
                str(output_path),
            ]
        )
        == 0
    )
    assert output_path.read_text(encoding="utf-8") == "# Mock report\n"

    config = captured["config"]
    assert config["max_revisions"] == 1
    assert config["max_subtasks"] == 3
    assert "escalation" not in config
    assert "models" not in config
    assert all(
        role_cfg == {"provider": "deepseek", "model": "deepseek-chat"}
        for role_cfg in config["agents"].values()
    )

    captured_out = capsys.readouterr()
    assert "Mode: eco (省钱模式)" in captured_out.out
    assert "Mode: eco" in captured_out.err


# --- End-to-end mocked runs -------------------------------------------------


def _plan_items(count: int) -> list[PlanItem]:
    return [
        PlanItem(
            title=f"Sub-task {i + 1}",
            query=f"multi-agent systems topic {i + 1}",
            description=f"Research topic {i + 1}.",
            difficulty="easy",
            needs=["fact_lookup"],
        )
        for i in range(count)
    ]


class _ModeFakeStructured:
    """Structured output for the mode end-to-end runs."""

    def __init__(self, schema: type, fake_llm: "_ModeFakeLLM") -> None:
        self._schema = schema
        self._fake_llm = fake_llm

    def invoke(self, prompt: str):  # noqa: ANN202 - mirrors the real API
        if self._schema is Plan:
            return Plan(subtasks=_plan_items(4))
        if self._schema is Critique:
            # Always ask for a revision: the revision budget is what
            # must stop the loop.
            return Critique(
                needs_revision=True,
                issues=["The report is too short."],
                suggestions=["Add more detail."],
            )
        if self._schema is EscalationJudgment:
            # Quality mode has escalation on: the evidence is fine, so
            # no stronger model is needed and no redo happens.
            return EscalationJudgment(
                needs_stronger_model=False,
                reason="The evidence is sufficient for a reliable summary.",
            )
        raise AssertionError(f"unexpected structured schema: {self._schema!r}")


class _ModeFakeLLM:
    """Canned chat model recording which (provider, model) each role used."""

    def __init__(self, provider: str, model: str, calls: list) -> None:
        self._provider = provider
        self._model = model
        self._calls = calls

    def invoke(self, prompt: str) -> SimpleNamespace:
        self._calls.append((self._provider, self._model))
        if "You are a Researcher" in prompt:
            return SimpleNamespace(
                content="Mock finding: the evidence is clear.",
                usage_metadata={"input_tokens": 100, "output_tokens": 50},
            )
        if "You are the Writer" in prompt:
            return SimpleNamespace(
                content="# Multi-agent systems in 2026\n\nMock report.\n",
                usage_metadata={"input_tokens": 200, "output_tokens": 100},
            )
        raise AssertionError(f"unexpected prompt: {prompt[:80]!r}")

    def with_structured_output(self, schema: type) -> _ModeFakeStructured:
        return _ModeFakeStructured(schema, self)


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


def _run_with_mode(
    monkeypatch: pytest.MonkeyPatch, mode_name: str
) -> tuple[dict, dict, list]:
    """Apply a mode to a fresh config and run the mocked graph.

    Returns (mode-applied config, final graph state, recorded LLM calls).
    """
    for var in (
        "SEARCH_MAX_RESULTS",
        "SEARCH_FETCH_TOP_N",
        "SEARCH_FETCH_MAX_CHARS",
    ):
        monkeypatch.delenv(var, raising=False)
    config = _base_config()
    apply_mode(config, mode_name)
    calls: list = []

    def _fake_get_llm(model=None, provider=None, temperature=0.0, custom_providers=None):  # noqa: ANN001, ANN202
        return _ModeFakeLLM(provider or "deepseek", model or "", calls)

    monkeypatch.setattr("researchcrew.llm.get_llm", _fake_get_llm)
    monkeypatch.setattr("researchcrew.agents.search_web", _fake_search_web)
    monkeypatch.setattr("researchcrew.agents.fetch_url", _fake_fetch_url)

    graph = build_graph(config=config)
    result = graph.invoke(
        {
            "question": QUESTION,
            "plan": [],
            "findings": [],
            "draft": "",
            "critique": "",
            "needs_revision": False,
            "revision_count": 0,
            "max_revisions": int(config["max_revisions"]),
            "usage": [],
            "escalations": [],
            "escalate_writer": False,
        }
    )
    return config, result, calls


def test_eco_run_caps_subtasks_and_revisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eco: the mocked Planner returns 4 sub-tasks, but the run uses at
    most 3; the Critic always asks for a revision, but the run stops
    after 1 round."""
    config, result, _calls = _run_with_mode(monkeypatch, "eco")
    assert config["max_revisions"] == 1
    assert config["max_subtasks"] == 3
    assert len(result["plan"]) == 3
    assert [t["id"] for t in result["plan"]] == ["T1", "T2", "T3"]
    assert len(result["findings"]) == 3
    assert result["revision_count"] == 1
    assert result["needs_revision"] is False
    assert result["draft"].startswith("# Multi-agent systems in 2026")


def test_quality_run_allows_three_revisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quality: the Critic always asks for a revision, and the run does
    3 rounds before the budget stops it; writer and critic ran on the
    strongest pool model."""
    config, result, calls = _run_with_mode(monkeypatch, "quality")
    assert config["max_revisions"] == 3
    assert config["max_subtasks"] == 5
    assert len(result["plan"]) == 4
    assert result["revision_count"] == 3
    assert result["needs_revision"] is False
    assert result["draft"].startswith("# Multi-agent systems in 2026")
    # Writer and critic calls went to the strongest pool model.
    assert ("openai", "gpt-4o") in calls
    # Researchers stayed on the cheap configured model (routing sends
    # these easy lookups to deepseek-chat).
    assert ("deepseek", "deepseek-chat") in calls


def test_default_mode_is_balanced() -> None:
    """No --mode flag means balanced."""
    from researchcrew.modes import DEFAULT_MODE

    assert DEFAULT_MODE == "balanced"
    assert get_mode(DEFAULT_MODE)["model_policy"] == "configured"
