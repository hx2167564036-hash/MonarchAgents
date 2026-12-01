"""Adapter interfaces for CLI agents and OpenAI/Anthropic-compatible APIs.

Reuses :mod:`researchcrew.llm` and :mod:`researchcrew.modes` directly by import
without duplicating provider or fallback logic.
"""

from __future__ import annotations

from researchcrew.llm import (
    BUILTIN_PROVIDERS,
    get_llm,
    get_llm_for_role,
    invoke_with_fallback,
)

SUPPORTED_CLI_ADAPTERS = ("claude_code", "codex", "gemini_cli")

__all__ = [
    "BUILTIN_PROVIDERS",
    "SUPPORTED_CLI_ADAPTERS",
    "get_llm",
    "get_llm_for_role",
    "invoke_with_fallback",
]
