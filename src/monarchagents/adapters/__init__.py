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

from .api import APIAdapter
from .base import AgentResult, BaseAdapter
from .cli import CLIAdapter

SUPPORTED_CLI_ADAPTERS = ("claude_code", "codex", "gemini_cli")

__all__ = [
    "APIAdapter",
    "AgentResult",
    "BUILTIN_PROVIDERS",
    "BaseAdapter",
    "CLIAdapter",
    "SUPPORTED_CLI_ADAPTERS",
    "get_llm",
    "get_llm_for_role",
    "invoke_with_fallback",
]
