"""API adapter reusing ResearchCrew's LLM factory and fallback logic."""

from __future__ import annotations

import time
from typing import Any

from researchcrew.llm import get_llm, invoke_with_fallback

from .base import AgentResult


class APIAdapter:
    """Adapter for OpenAI/Anthropic/Ollama-compatible API models."""

    def __init__(
        self,
        provider: str = "deepseek",
        model: str | None = None,
        temperature: float = 0.0,
        fallback: tuple[str, str] | None = None,
        custom_providers: dict[str, Any] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.fallback = fallback
        self.custom_providers = custom_providers

    def dispatch(
        self, prompt: str, *, cwd: str | None = None, timeout: int = 180
    ) -> AgentResult:
        del cwd, timeout
        llm = get_llm(
            model=self.model,
            provider=self.provider,
            temperature=self.temperature,
            custom_providers=self.custom_providers,
        )
        started = time.perf_counter()
        resp = invoke_with_fallback(
            llm,
            lambda m: m.invoke(prompt),
            fallback=self.fallback,
            custom_providers=self.custom_providers,
        )
        seconds = time.perf_counter() - started
        meta = getattr(resp, "usage_metadata", None) or {}
        in_tok = meta.get("input_tokens") if isinstance(meta, dict) else None
        out_tok = meta.get("output_tokens") if isinstance(meta, dict) else None
        model_name = getattr(resp, "model_name", None) or self.model or self.provider
        return AgentResult(
            content=str(getattr(resp, "content", resp)),
            model=f"{self.provider}/{model_name}",
            seconds=round(seconds, 3),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
