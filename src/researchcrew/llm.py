"""Configurable LLM client factory.

Supports two providers, chosen by ``LLM_PROVIDER`` (``deepseek`` by
default, or ``openai``). DeepSeek is reached through its OpenAI-compatible
endpoint, so both providers are built with ``langchain_openai.ChatOpenAI``.
API keys come from environment variables (see ``.env.example``).

Two features live here for the v0.2 "switching agents" goal:

- **Per-role model routing**: :func:`get_llm_for_role` resolves a
  provider/model per agent role from a config dict (``agents.<role>``),
  falling back to the top-level ``provider``/``model`` and then to the
  provider defaults, so e.g. the Writer can run on a stronger model
  while the Researchers run on a cheap one.
- **Handoff on failure**: :func:`invoke_with_fallback` retries a failed
  LLM call once with a configured fallback provider/model when the
  failure looks like a rate limit or a context-length error. Transient
  connection errors (dropped connections, timeouts, 5xx) are retried
  twice on the same model first (backoff 2s, then 5s) before the
  fallback is tried; auth / bad-request / not-found errors fail fast.
- **Proactive escalation**: :func:`get_escalation_llm` builds the
  stronger model from the ``escalation:`` section of the config (or
  returns ``None`` when escalation is disabled), so an agent that
  judges its own step too hard can hand it off to a stronger model.
- **Custom providers**: any OpenAI-compatible endpoint can be added in
  config.yaml under ``custom_providers:`` (base_url + the env var name
  holding its key). A role, a model-pool entry, the fallback, or the
  escalation model can then name it like a built-in provider, and the
  key itself stays in ``.env``, never in the config file.
- **Capability-based routing**: :func:`get_llm_by_key` builds the model
  for a key of the ``models:`` registry (see
  :mod:`researchcrew.router`), so a sub-task the Router assigned to a
  specific model actually runs on it. An unknown key returns ``None``
  and the caller falls back to the role's normal model.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from typing import Any, TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

# Built-in provider registry:
# provider -> {label, default_model, base_url, api_key_env, protocol}
BUILTIN_PROVIDERS: dict[str, dict[str, str | None]] = {
    "deepseek": {
        "label": "DeepSeek",
        "default_model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "protocol": "openai",
    },
    "openai": {
        "label": "OpenAI",
        "default_model": "gpt-4o-mini",
        "base_url": None,
        "api_key_env": "OPENAI_API_KEY",
        "protocol": "openai",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "default_model": "claude-sonnet-4-20250514",
        "base_url": None,
        "api_key_env": "ANTHROPIC_API_KEY",
        "protocol": "anthropic",
    },
    "gemini": {
        "label": "Google Gemini",
        "default_model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "protocol": "openai",
    },
    "openrouter": {
        "label": "OpenRouter",
        "default_model": "anthropic/claude-sonnet-4",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "protocol": "openai",
    },
    "grok": {
        "label": "xAI Grok",
        "default_model": "grok-3-mini",
        "base_url": "https://api.x.ai/v1",
        "api_key_env": "XAI_API_KEY",
        "protocol": "openai",
    },
    "qwen": {
        "label": "Alibaba Qwen (通义千问)",
        "default_model": "qwen-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "protocol": "openai",
    },
    "kimi": {
        "label": "Moonshot Kimi",
        "default_model": "moonshot-v1-8k",
        "base_url": "https://api.moonshot.cn/v1",
        "api_key_env": "MOONSHOT_API_KEY",
        "protocol": "openai",
    },
    "glm": {
        "label": "Zhipu GLM (智谱)",
        "default_model": "glm-4-flash",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key_env": "ZHIPUAI_API_KEY",
        "protocol": "openai",
    },
    "ollama": {
        "label": "Ollama (Local)",
        "default_model": "llama3.2",
        "base_url": "http://localhost:11434/v1",
        "api_key_env": "OLLAMA_API_KEY",
        "protocol": "ollama",
    },
}

DEFAULT_MODELS = {
    name: str(spec["default_model"]) for name, spec in BUILTIN_PROVIDERS.items()
}

ROLES = (
    "planner",
    "researcher",
    "writer",
    "fact_checker",
    "critic",
    "translator",
)

# Substrings (lowercased) that mark an error as a rate-limit or
# context-length failure — the two cases worth handing off to a fallback
# model instead of failing the whole run.
_RETRYABLE_MARKERS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "429",
    "context length",
    "context_length",
    "context-length",
    "maximum context length",
    "token limit",
    "tokens exceeds",
)

# Class-name (lowercased) and message substrings that mark an error as a
# transient connection / timeout / server failure — the kind worth
# retrying on the same model before handing off. Authentication (401/403),
# bad-request (400) and not-found (404) errors are deliberately NOT here:
# they fail fast instead of burning retries on a mistake that will not
# fix itself.
_TRANSIENT_CLASS_MARKERS = (
    "apiconnectionerror",
    "connectionerror",
    "connecterror",
    "remoteprotocolerror",
    "timeout",
    "serviceunavailable",
    "internalservererror",
    "badgateway",
)
_TRANSIENT_MESSAGE_MARKERS = (
    "connection error",
    "connection refused",
    "connection reset",
    "connection aborted",
    "connection closed",
    "server disconnected",
    "timed out",
    "temporarily unavailable",
    "service unavailable",
    "internal server error",
    "bad gateway",
    "gateway timeout",
)
# Auth (401/403), bad-request (400) and not-found (404) errors fail fast:
# they are checked BEFORE the transient markers below, so a provider
# request id or token count in the message can never make a permanent
# error look retryable.
_PERMANENT_STATUS_RE = re.compile(r"\b(?:400|401|403|404)\b")
_PERMANENT_CLASS_MARKERS = ("authenticationerror", "permissiondenied")

# 5xx / 408 status codes as whole numbers, so a message like "requested
# 15000 tokens" is not mistaken for a 500.
_TRANSIENT_STATUS_RE = re.compile(r"\b(?:408|500|502|503|504)\b")

T = TypeVar("T")


def resolve_custom_provider(
    name: str, custom_providers: dict | None
) -> dict | None:
    """The ``custom_providers:`` entry for ``name``, or None.

    ``custom_providers`` is the ``custom_providers:`` section of
    config.yaml: ``{name: {"base_url": ..., "api_key_env": ...}}``.
    Returns None when the section is missing, not a dict, or has no
    entry for ``name`` — the caller then treats the provider as unknown.
    """
    if not isinstance(custom_providers, dict):
        return None
    entry = custom_providers.get(name)
    return entry if isinstance(entry, dict) else None


def _build_custom_llm(
    provider: str,
    model: str,
    temperature: float,
    entry: dict,
) -> ChatOpenAI:
    """Build a ChatOpenAI client for a custom-provider entry.

    The key is read from the env var named by the entry's
    ``api_key_env`` — the key itself never lives in the config file.
    Raises ValueError when the entry is incomplete (no ``base_url`` or
    no ``api_key_env``) or the key env var is unset.
    """
    base_url = str(entry.get("base_url") or "")
    api_key_env = str(entry.get("api_key_env") or "")
    if not base_url:
        raise ValueError(
            f"Custom provider {provider!r} has no base_url configured "
            "(set it under custom_providers in config.yaml)."
        )
    if not api_key_env:
        raise ValueError(
            f"Custom provider {provider!r} has no api_key_env configured "
            "(set it under custom_providers in config.yaml)."
        )
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise ValueError(
            f"{api_key_env} is not set. Enter the key for the custom provider "
            f"{provider!r} in the app: Settings -> your agent -> API Key. "
            f"(Alternatives: set the {api_key_env} environment variable, or "
            f"put {api_key_env}=... in a .env file.)"
            f"（在应用「设置」页为该智能体填写 API Key，或设置环境变量 {api_key_env}。）"
        )
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=60,
        max_retries=0,
    )


def get_llm(
    model: str | None = None,
    provider: str | None = None,
    temperature: float = 0.0,
    custom_providers: dict | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> ChatOpenAI | ChatAnthropic:
    """Build a chat model for the requested provider.

    Resolution order for the model name: the ``model`` argument, then the
    ``LLM_MODEL`` env var, then ``<PROVIDER>_MODEL``, then the provider
    default. The provider is the ``provider`` argument, else
    ``LLM_PROVIDER`` (default ``deepseek``).
    """
    resolved_provider = (provider or os.getenv("LLM_PROVIDER", "deepseek")).lower()
    custom_entry = resolve_custom_provider(resolved_provider, custom_providers)
    if resolved_provider not in DEFAULT_MODELS and custom_entry is None:
        raise ValueError(
            f"Unknown LLM provider: {resolved_provider!r} "
            "(expected a built-in provider or one defined in "
            "config.yaml under custom_providers)"
        )

    resolved_model = (
        model
        or os.getenv("LLM_MODEL")
        or os.getenv(f"{resolved_provider.upper()}_MODEL")
        or DEFAULT_MODELS.get(resolved_provider)
    )

    if custom_entry is not None:
        if not resolved_model:
            raise ValueError(
                f"No model configured for custom provider "
                f"{resolved_provider!r}. Set it in config.yaml "
                "(agents:/models:/fallback:/escalation:) or with the "
                "LLM_MODEL env var."
            )
        if api_key is not None or base_url is not None:
            effective_base = base_url or str(custom_entry.get("base_url") or "")
            effective_key = api_key or os.getenv(str(custom_entry.get("api_key_env") or ""))
            if not effective_base or not effective_key:
                raise ValueError(
                    f"Custom provider {resolved_provider!r} requires base_url and api_key."
                )
            return ChatOpenAI(
                model=resolved_model,
                api_key=effective_key,
                base_url=effective_base,
                temperature=temperature,
        timeout=60,
        max_retries=0,
            )
        return _build_custom_llm(
            resolved_provider, resolved_model, temperature, custom_entry
        )

    spec = BUILTIN_PROVIDERS[resolved_provider]
    protocol = spec["protocol"]
    if protocol == "ollama":
        effective_base = (
            base_url or os.getenv("OLLAMA_BASE_URL") or str(spec["base_url"])
        )
        effective_key = api_key or os.getenv("OLLAMA_API_KEY") or "ollama"
        return ChatOpenAI(
            model=resolved_model,
            api_key=effective_key,
            base_url=effective_base,
            temperature=temperature,
        timeout=60,
        max_retries=0,
        )

    key_env = str(spec["api_key_env"])
    effective_key = api_key or os.getenv(key_env)
    if not effective_key:
        raise ValueError(
            f"{key_env} is not set. Enter your {spec['label']} key in the app: "
            "Settings -> your agent -> API Key. "
            f"(Alternatives: set the {key_env} environment variable, or put "
            f"{key_env}=... in a .env file.)"
            f"（在应用「设置」页为该智能体填写 API Key，或设置环境变量 {key_env}。）"
        )
    if protocol == "anthropic":
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "api_key": effective_key,
            "temperature": temperature,
        }
        if base_url:
            kwargs["base_url"] = base_url
        kwargs.setdefault("timeout", 60)
        kwargs.setdefault("max_retries", 0)
        return ChatAnthropic(**kwargs)

    effective_base = base_url or spec["base_url"]
    openai_kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": effective_key,
        "temperature": temperature,
        "timeout": 60,
        "max_retries": 0,
    }
    if effective_base:
        openai_kwargs["base_url"] = effective_base
    return ChatOpenAI(**openai_kwargs)


def resolve_role_model(
    role: str, config: dict | None = None
) -> tuple[str, str]:
    """Resolve ``(provider, model)`` for an agent role from a config dict.

    Resolution order: ``config["agents"][role]`` (provider/model), then the
    top-level ``config["provider"]``/``config["model"]``, then the
    ``LLM_PROVIDER``/``LLM_MODEL`` env vars, then the provider default.
    Unknown roles fall back to the top-level defaults.
    """
    cfg = config or {}
    role_cfg = ((cfg.get("agents") or {}).get(role) or {}) if isinstance(
        cfg.get("agents"), dict
    ) else {}
    provider = (
        str(role_cfg.get("provider") or cfg.get("provider") or "")
        or os.getenv("LLM_PROVIDER", "deepseek")
    ).lower()
    is_custom = resolve_custom_provider(provider, cfg.get("custom_providers"))
    if provider not in DEFAULT_MODELS and is_custom is None:
        raise ValueError(
            f"Unknown LLM provider for role {role!r}: {provider!r} "
            "(expected 'deepseek', 'openai', or a provider defined in "
            "config.yaml under custom_providers)"
        )
    model = (
        role_cfg.get("model")
        or cfg.get("model")
        or os.getenv("LLM_MODEL")
        or os.getenv(f"{provider.upper()}_MODEL")
        or DEFAULT_MODELS.get(provider)
    )
    if not model:
        # Custom providers have no built-in default model, so a role
        # naming one must also name a model.
        raise ValueError(
            f"No model configured for role {role!r} with custom provider "
            f"{provider!r}. Set the model in config.yaml "
            "(agents:/models:/fallback:/escalation:) or with the "
            "LLM_MODEL env var."
        )
    return provider, str(model)


def get_llm_for_role(
    role: str,
    config: dict | None = None,
    temperature: float | None = None,
) -> ChatOpenAI:
    """Build the chat model configured for one agent role.

    ``config`` is the loaded ``config.yaml`` dict. A role entry without a
    model (or an unknown role) falls back to the top-level defaults, so a
    config with no ``agents:`` section behaves exactly like :func:`get_llm`.
    """
    provider, model = resolve_role_model(role, config)
    resolved_temperature = (
        temperature
        if temperature is not None
        else float((config or {}).get("temperature", 0.0))
    )
    return get_llm(
        model=model,
        provider=provider,
        temperature=resolved_temperature,
        custom_providers=(config or {}).get("custom_providers"),
    )


def resolve_model_by_key(
    model_key: str, config: dict | None = None
) -> tuple[str, str] | None:
    """Resolve ``(provider, model)`` for a ``models:`` registry key.

    Returns ``None`` when the key is empty or missing from the registry,
    the entry is incomplete, or the provider is unknown — the caller
    then falls back to the role's normal model instead of crashing.
    A provider counts as known when it is a built-in (``deepseek``,
    ``openai``) or defined in the config's ``custom_providers:``.
    """
    if not model_key:
        return None
    cfg = config or {}
    models = cfg.get("models")
    if not isinstance(models, dict):
        return None
    entry = models.get(model_key)
    if not isinstance(entry, dict):
        return None
    provider = str(entry.get("provider") or "").lower()
    model = str(entry.get("model") or "")
    if not provider or not model:
        return None
    if provider not in DEFAULT_MODELS and (
        resolve_custom_provider(provider, cfg.get("custom_providers")) is None
    ):
        return None
    return provider, model


def get_llm_by_key(
    model_key: str,
    config: dict | None = None,
    temperature: float | None = None,
) -> ChatOpenAI | None:
    """Build the chat model for a ``models:`` registry key, or None.

    Like :func:`get_llm_for_role` but for a model-pool key chosen by the
    Router. Returns ``None`` when the key is unknown so the caller can
    fall back to the role's normal model; never raises for a bad key.
    """
    resolved = resolve_model_by_key(model_key, config)
    if resolved is None:
        return None
    provider, model = resolved
    resolved_temperature = (
        temperature
        if temperature is not None
        else float((config or {}).get("temperature", 0.0))
    )
    return get_llm(
        model=model,
        provider=provider,
        temperature=resolved_temperature,
        custom_providers=(config or {}).get("custom_providers"),
    )


def resolve_escalation_model(
    config: dict | None = None,
) -> tuple[str, str] | None:
    """Resolve ``(provider, model)`` for proactive escalation, or None.

    Reads the ``escalation:`` section of the config. A missing section,
    a non-dict section, or an incomplete one (no provider or no model)
    means escalation is disabled: no extra LLM calls are made and no
    error is raised.
    """
    cfg = config or {}
    esc = cfg.get("escalation")
    if not isinstance(esc, dict):
        return None
    provider = str(esc.get("provider") or "").lower()
    model = str(esc.get("model") or "")
    if not provider or not model:
        return None
    if provider not in DEFAULT_MODELS and (
        resolve_custom_provider(provider, cfg.get("custom_providers")) is None
    ):
        raise ValueError(
            f"Unknown LLM provider for escalation: {provider!r} "
            "(expected 'deepseek', 'openai', or a provider defined in "
            "config.yaml under custom_providers)"
        )
    return provider, model


def get_escalation_llm(
    config: dict | None = None,
    temperature: float | None = None,
) -> ChatOpenAI | None:
    """Build the escalation model, or None when escalation is disabled.

    Like :func:`get_llm_for_role` but for the single ``escalation:``
    model. Raises ValueError when the escalation provider's API key is
    missing — escalation is only attempted when it is configured, so a
    missing key is a configuration error, not a silent no-op.
    """
    resolved = resolve_escalation_model(config)
    if resolved is None:
        return None
    provider, model = resolved
    resolved_temperature = (
        temperature
        if temperature is not None
        else float((config or {}).get("temperature", 0.0))
    )
    return get_llm(
        model=model,
        provider=provider,
        temperature=resolved_temperature,
        custom_providers=(config or {}).get("custom_providers"),
    )


def is_retryable_error(exc: BaseException) -> bool:
    """True when an error looks like a rate limit or context-length error.

    Matches on the exception class name and message, so it works for
    provider SDK errors (``RateLimitError``, ``...ContextLength...``) as
    well as plain errors carrying the provider's message text.
    """
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _RETRYABLE_MARKERS)


def is_transient_error(exc: BaseException) -> bool:
    """True when an error looks like a transient connection/timeout/5xx failure.

    Matches on the exception class name and message, like
    :func:`is_retryable_error`, so it works for provider SDK errors
    (``APIConnectionError``, ``APITimeoutError``) as well as plain
    errors carrying the provider's message text. Auth (401/403),
    bad-request (400) and not-found (404) errors are not transient and
    must fail fast.
    """
    text = f"{type(exc).__name__} {exc}".lower()
    if _PERMANENT_STATUS_RE.search(text) or any(
        marker in text for marker in _PERMANENT_CLASS_MARKERS
    ):
        return False
    if _TRANSIENT_STATUS_RE.search(text):
        return True
    return any(
        marker in text
        for marker in _TRANSIENT_CLASS_MARKERS + _TRANSIENT_MESSAGE_MARKERS
    )


# Retries for transient errors on one model: first try, then a retry
# after 2s, then a retry after 5s.
_CONNECTION_RETRIES = 2
_CONNECTION_BACKOFFS = (2.0, 5.0)


def _call_with_transient_retries(
    call: Callable[[Any], T],
    llm: Any,
    sleep: Callable[[float], None],
) -> T:
    """Call ``call(llm)``, retrying transient errors up to 2 times.

    Non-transient errors are re-raised immediately without sleeping.
    When all attempts fail with transient errors, the last one is raised.
    """
    last_exc: Exception | None = None
    for attempt in range(_CONNECTION_RETRIES + 1):
        try:
            return call(llm)
        except Exception as exc:  # noqa: BLE001 - classified below
            if not is_transient_error(exc):
                raise
            last_exc = exc
            if attempt < _CONNECTION_RETRIES:
                sleep(_CONNECTION_BACKOFFS[attempt])
    # Unreachable in practice: the loop only ends by returning or raising.
    assert last_exc is not None
    raise last_exc


def _build_fallback_llm(
    fallback: dict, custom_providers: dict | None
) -> Any:
    """Build the fallback chat model (raises on a missing key or unknown provider)."""
    return get_llm(
        provider=fallback.get("provider"),
        model=fallback.get("model"),
        custom_providers=custom_providers,
    )


def invoke_with_fallback(
    llm: Any,
    call: Callable[[Any], T],
    fallback: dict | None = None,
    custom_providers: dict | None = None,
    sleep: Callable[[float], None] | None = None,
) -> T:
    """Call ``call(llm)`` with retries and, when configured, a fallback model.

    ``call`` is a function taking a chat model and returning its result,
    e.g. ``lambda m: m.invoke(prompt)`` or ``lambda m:
    m.with_structured_output(Plan).invoke(prompt)``. ``fallback`` is a
    ``{"provider": ..., "model": ...}`` dict (the ``fallback:`` section of
    config.yaml); the provider may be a built-in or a custom provider
    defined in ``custom_providers``.

    Retry policy:
    - Transient errors (dropped connections, timeouts, 5xx responses)
      are retried up to 2 times on the same model with a backoff of 2s
      then 5s. If they persist and a fallback is configured, the same
      call is tried on the fallback model (with its own transient
      retries); if that also fails, the last error is raised.
    - Rate-limit / context-length errors are handed off once to the
      fallback model (existing behavior); if the fallback fails, the
      original error is re-raised.
    - Anything else (auth errors, bad requests, not found, ...) fails
      fast: no retry, no fallback, the original error is raised.

    ``sleep`` is the backoff function (``time.sleep`` by default); tests
    pass a recorder to avoid real delays.
    """
    sleep_fn = sleep if sleep is not None else time.sleep
    try:
        return _call_with_transient_retries(call, llm, sleep_fn)
    except Exception as exc:  # noqa: BLE001 - classified below
        if fallback is None:
            raise
        if is_retryable_error(exc):
            # Rate-limit / context-length: one handoff to the fallback
            # (existing behavior). The fallback attempt itself gets
            # transient retries. If it fails, the original error surfaces.
            try:
                fallback_llm = _build_fallback_llm(fallback, custom_providers)
                return _call_with_transient_retries(call, fallback_llm, sleep_fn)
            except Exception:
                raise exc from None
        if is_transient_error(exc):
            # Transient error that survived the primary retries: try the
            # fallback (with its own transient retries). If the fallback
            # cannot even be built, the original error surfaces; if it
            # is built and its calls fail, the last error surfaces.
            try:
                fallback_llm = _build_fallback_llm(fallback, custom_providers)
            except Exception:
                raise exc from None
            return _call_with_transient_retries(call, fallback_llm, sleep_fn)
        raise
