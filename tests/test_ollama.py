"""Tests for built-in Ollama local model provider (v0.3)."""

from __future__ import annotations

from researchcrew.llm import DEFAULT_MODELS, get_llm, get_llm_for_role
from researchcrew.modes import resolve_model_overrides


def test_ollama_is_builtin_no_api_key_needed(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    assert "ollama" in DEFAULT_MODELS
    client = get_llm(provider="ollama")
    assert client.model_name == DEFAULT_MODELS["ollama"]
    assert str(client.openai_api_base) == "http://localhost:11434/v1"


def test_ollama_respects_custom_base_url_and_role_config(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/v1")
    cfg = {
        "agents": {
            "researcher": {"provider": "ollama", "model": "qwen2.5:7b"},
        }
    }
    client = get_llm_for_role("researcher", cfg)
    assert client.model_name == "qwen2.5:7b"
    assert str(client.openai_api_base) == "http://127.0.0.1:11435/v1"


def test_eco_mode_prefers_free_local_ollama_over_paid_cloud():
    pool = {
        "deepseek-chat": {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "cost": 1,
            "best_for": ["fact_lookup", "general"],
        },
        "ollama-llama3": {
            "provider": "ollama",
            "model": "llama3.2",
            "cost": 0,
            "best_for": ["fact_lookup", "general"],
        },
    }
    overrides = resolve_model_overrides("cheapest", pool, None)
    assert overrides["planner"] == {"provider": "ollama", "model": "llama3.2"}
    assert overrides["researcher"] == {"provider": "ollama", "model": "llama3.2"}
