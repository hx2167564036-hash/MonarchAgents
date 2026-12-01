"""Base adapter contract for CLI and API agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class AgentResult:
    """Normalized output from any CLI or API agent."""

    content: str
    model: str = ""
    seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    events: list[dict[str, Any]] = field(default_factory=list)


class BaseAdapter(Protocol):
    """Unified interface for dispatching work to an agent."""

    def dispatch(
        self, prompt: str, *, cwd: str | None = None, timeout: int = 180
    ) -> AgentResult: ...
