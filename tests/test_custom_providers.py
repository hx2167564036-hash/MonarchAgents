"""Tests for custom OpenAI-compatible providers (config.yaml
``custom_providers:``). All LLM clients are mocked or constructed without
network access; no real API key is needed or used.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from researchcrew.llm import (
    get_escalation_llm,
    get_llm,
    get_llm_by_key,
    get_llm_for_role,
    invoke_with_fallback,
    resolve_escalation_model,
    resolve_model_by_key,
    resolve_role_model,
)
from researchcrew.main import load_config
from researchcrew.modes import resolve_model_overrides

BAIFAN_ENTRY = {
    "base_url": "https://baifanapi.awstme.top/v1",
    "api_key_env": "BAIFAN_API_KEY",
}
CUSTOM_PROVIDERS = {"baifan": dict(BAIFAN_ENTRY)}

CONFIG = {
    "provider": "deepseek",
    "model": "",
    "custom_providers": CUSTOM_PROVIDERS,
    "agents": {
        "researcher": {
            "provider": "baifan",
            "model": "deepseek-v4.1-flash-eco",
        },
    },
    "models": {
        "deepseek-v4.1-flash-eco": {
            "provider": "baifan",
            "model": "deepseek-v4.1-flash-eco",
            "cost": 1,
            "best_for": ["fact_lookup", "general"],
        },
        "mystery-model": {
            "provider": "nope",
            "model": "mystery-model",
            "cost": 1,
            "best_for": ["general"],
        },
    },
}


class _FakeChatOpenAI:
    """Stand-in for langchain_openai.ChatOpenAI; records constructor kwargs."""

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        self.kwargs = kwargs
        self.model_name = kwargs.get("model")
        self.openai_api_base = kwargs.get("base_url")

    def invoke(self, prompt: str) -> SimpleNamespace:
        return SimpleNamespace(content="mock reply from custom provider")


class _FlakyLLM:
    """Chat model that always fails with a rate-limit error."""

    def invoke(self, prompt: str) -> SimpleNamespace:
        raise RuntimeError("Rate limit exceeded for this model (429).")


@pytest.fixture()
def baifan_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dummy key for the baifan env var (never a real key)."""
    monkeypatch.setenv("BAIFAN_API_KEY", "test-key-not-real")


# --- Building a client for a custom provider -------------------------------


def test_custom_provider_builds_client_at_base_url(
    monkeypatch: pytest.MonkeyPatch, baifan_key: None
) -> None:
    """A custom provider resolves to a client pointed at its base_url."""
    built: dict = {}

    def _record_chat_openai(**kwargs):  # noqa: ANN001, ANN003
        built.update(kwargs)
        return _FakeChatOpenAI(**kwargs)

    monkeypatch.setattr("researchcrew.llm.ChatOpenAI", _record_chat_openai)
    client = get_llm(
        provider="baifan",
        model="deepseek-v4.1-flash-eco",
        custom_providers=CUSTOM_PROVIDERS,
    )
    assert built["base_url"] == "https://baifanapi.awstme.top/v1"
    assert built["api_key"] == "test-key-not-real"
    assert built["model"] == "deepseek-v4.1-flash-eco"
    assert isinstance(client, _FakeChatOpenAI)


def test_custom_provider_client_constructs_without_network(
    baifan_key: None,
) -> None:
    """The real ChatOpenAI class accepts a custom base_url (no call made)."""
    from langchain_openai import ChatOpenAI

    client = get_llm(
        provider="baifan",
        model="deepseek-v4.1-flash-eco",
        custom_providers=CUSTOM_PROVIDERS,
    )
    assert isinstance(client, ChatOpenAI)
    assert client.openai_api_base == "https://baifanapi.awstme.top/v1"
    assert client.model_name == "deepseek-v4.1-flash-eco"


def test_custom_provider_missing_key_raises_naming_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing key env var fails with an error naming that env var."""
    monkeypatch.delenv("BAIFAN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="BAIFAN_API_KEY is not set"):
        get_llm(
            provider="baifan",
            model="deepseek-v4.1-flash-eco",
            custom_providers=CUSTOM_PROVIDERS,
        )


def test_custom_provider_incomplete_entry_raises(
    monkeypatch: pytest.MonkeyPatch, baifan_key: None
) -> None:
    """An entry without base_url or api_key_env is a config error."""
    with pytest.raises(ValueError, match="no base_url"):
        get_llm(
            provider="broken",
            model="some-model",
            custom_providers={
                "broken": {"api_key_env": "BAIFAN_API_KEY"},
            },
        )
    with pytest.raises(ValueError, match="no api_key_env"):
        get_llm(
            provider="broken",
            model="some-model",
            custom_providers={
                "broken": {"base_url": "https://example.com/v1"},
            },
        )


def test_custom_provider_without_model_raises(
    monkeypatch: pytest.MonkeyPatch, baifan_key: None
) -> None:
    """Custom providers have no built-in default model, so one is required."""
    for name in ("LLM_MODEL", "BAIFAN_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="No model configured"):
        get_llm(provider="baifan", custom_providers=CUSTOM_PROVIDERS)


def test_unknown_provider_still_raises() -> None:
    """A name that is neither built-in nor custom is still an error."""
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        get_llm(
            provider="nope",
            model="some-model",
            custom_providers=CUSTOM_PROVIDERS,
        )


# --- Wiring: roles, model pool, fallback, escalation -----------------------


def test_role_with_custom_provider(
    monkeypatch: pytest.MonkeyPatch, baifan_key: None
) -> None:
    """A role configured with provider baifan uses the custom provider."""
    seen: dict = {}

    def _record_get_llm(
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.0,
        custom_providers: dict | None = None,
    ):
        seen.update(
            provider=provider, model=model, custom_providers=custom_providers
        )
        return object()

    monkeypatch.setattr("researchcrew.llm.get_llm", _record_get_llm)
    assert resolve_role_model("researcher", CONFIG) == (
        "baifan",
        "deepseek-v4.1-flash-eco",
    )
    get_llm_for_role("researcher", CONFIG)
    assert seen["provider"] == "baifan"
    assert seen["model"] == "deepseek-v4.1-flash-eco"
    assert seen["custom_providers"] == CUSTOM_PROVIDERS


def test_role_with_custom_provider_missing_model_raises() -> None:
    """A custom-provider role without a model anywhere is a config error."""
    config = {
        "custom_providers": CUSTOM_PROVIDERS,
        "agents": {"writer": {"provider": "baifan"}},
    }
    with pytest.raises(ValueError, match="No model configured"):
        resolve_role_model("writer", config)


def test_model_key_with_custom_provider(
    monkeypatch: pytest.MonkeyPatch, baifan_key: None
) -> None:
    """A model-pool key whose provider is custom resolves and builds."""
    assert resolve_model_by_key("deepseek-v4.1-flash-eco", CONFIG) == (
        "baifan",
        "deepseek-v4.1-flash-eco",
    )
    seen: dict = {}

    def _record_get_llm(
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.0,
        custom_providers: dict | None = None,
    ):
        seen.update(provider=provider, model=model)
        return object()

    monkeypatch.setattr("researchcrew.llm.get_llm", _record_get_llm)
    get_llm_by_key("deepseek-v4.1-flash-eco", CONFIG)
    assert seen == {
        "provider": "baifan",
        "model": "deepseek-v4.1-flash-eco",
    }


def test_model_key_unknown_provider_returns_none() -> None:
    """A pool entry naming an unknown provider is ignored, never fatal."""
    assert resolve_model_by_key("mystery-model", CONFIG) is None
    assert get_llm_by_key("mystery-model", CONFIG) is None


def test_fallback_can_target_custom_provider(
    monkeypatch: pytest.MonkeyPatch, baifan_key: None
) -> None:
    """A rate-limit error retries on a custom-provider fallback model."""
    built: dict = {}
    fallback_llm = _FakeChatOpenAI(model="deepseek-v4.1-flash-eco")

    def _record_get_llm(
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.0,
        custom_providers: dict | None = None,
    ):
        built.update(
            provider=provider, model=model, custom_providers=custom_providers
        )
        return fallback_llm

    monkeypatch.setattr("researchcrew.llm.get_llm", _record_get_llm)
    result = invoke_with_fallback(
        _FlakyLLM(),
        lambda m: m.invoke("hello"),
        fallback={"provider": "baifan", "model": "deepseek-v4.1-flash-eco"},
        custom_providers=CUSTOM_PROVIDERS,
    )
    assert built["provider"] == "baifan"
    assert built["model"] == "deepseek-v4.1-flash-eco"
    assert built["custom_providers"] == CUSTOM_PROVIDERS
    assert result.content == "mock reply from custom provider"


def test_escalation_can_target_custom_provider(
    monkeypatch: pytest.MonkeyPatch, baifan_key: None
) -> None:
    """The escalation model may be a custom provider; unknown ones error."""
    config = dict(CONFIG)
    config["escalation"] = {
        "provider": "baifan",
        "model": "deepseek-v4-pro",
    }
    assert resolve_escalation_model(config) == ("baifan", "deepseek-v4-pro")
    llm = get_escalation_llm(config)
    assert llm.model_name == "deepseek-v4-pro"
    assert llm.openai_api_base == "https://baifanapi.awstme.top/v1"

    config["escalation"] = {"provider": "nope", "model": "some-model"}
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        resolve_escalation_model(config)


# --- Modes pick custom pool models -----------------------------------------


def test_modes_pick_baifan_pool_models() -> None:
    """Cheapest/strongest resolution works over custom pool models."""
    cheapest_pool = {
        "deepseek-v4.1-flash-eco": {
            "provider": "baifan",
            "model": "deepseek-v4.1-flash-eco",
            "cost": 1,
            "best_for": ["fact_lookup", "general"],
        },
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
            "best_for": ["deep_reasoning", "analysis", "writing"],
        },
    }
    # Cost-1 tie is broken by pool order, so the first entry (baifan) wins.
    cheapest = resolve_model_overrides("cheapest", cheapest_pool, None)
    assert set(cheapest) == {"planner", "researcher", "writer", "critic"}
    assert all(
        override == {
            "provider": "baifan",
            "model": "deepseek-v4.1-flash-eco",
        }
        for override in cheapest.values()
    )

    strongest_pool = {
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
        "deepseek-v4-pro": {
            "provider": "baifan",
            "model": "deepseek-v4-pro",
            "cost": 3,
            "best_for": ["deep_reasoning", "analysis", "writing"],
        },
    }
    strongest = resolve_model_overrides("strongest", strongest_pool, None)
    assert set(strongest) == {"writer", "critic"}
    assert all(
        override == {"provider": "baifan", "model": "deepseek-v4-pro"}
        for override in strongest.values()
    )


# --- The shipped config.yaml wires baifan in -------------------------------


def test_shipped_config_defines_baifan() -> None:
    """The repo's config.yaml defines baifan and its three pool models."""
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = load_config(str(config_path))
    baifan = config["custom_providers"]["baifan"]
    assert baifan["base_url"] == "https://baifanapi.awstme.top/v1"
    assert baifan["api_key_env"] == "BAIFAN_API_KEY"
    for key in (
        "deepseek-v4.1-flash-eco",
        "deepseek-v4.1-flash",
        "deepseek-v4-pro",
    ):
        entry = config["models"][key]
        assert entry["provider"] == "baifan"
        assert entry["model"] == key
