"""Unified ToolRegistry for built-in tools, MCP tools, and GitHub skills."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from researchcrew.tools import fetch_url, search_web


@dataclass
class ToolSpec:
    """One callable tool exposed to API agents."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[[dict[str, Any]], str]
    source: str = "builtin"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Holds all enabled tools and enforces position-level allowlists."""

    def __init__(self, include_builtins: bool = True) -> None:
        self._tools: dict[str, ToolSpec] = {}
        if include_builtins:
            self._register_builtins()

    def _register_builtins(self) -> None:
        self.register(
            ToolSpec(
                name="web_search",
                description="Search the web for current information and URLs.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "max_results": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
                fn=lambda args: str(
                    search_web(
                        str(args.get("query") or ""),
                        max_results=int(args.get("max_results") or 5),
                    )
                ),
                source="builtin",
            )
        )
        self.register(
            ToolSpec(
                name="fetch_url",
                description="Fetch and extract plain text from a web URL.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "HTTP/HTTPS URL"},
                        "max_chars": {"type": "integer", "default": 4000},
                    },
                    "required": ["url"],
                },
                fn=lambda args: fetch_url(
                    str(args.get("url") or ""),
                    max_chars=int(args.get("max_chars") or 4000),
                ),
                source="builtin",
            )
        )

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_tools(self, allowed: list[str] | None = None) -> list[ToolSpec]:
        if allowed:
            allow_set = set(allowed)
            return [t for t in self._tools.values() if t.name in allow_set]
        return list(self._tools.values())

    def to_openai_tools(self, allowed: list[str] | None = None) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self.list_tools(allowed=allowed)]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        allowed: list[str] | None = None,
    ) -> str:
        if allowed and name not in allowed:
            raise PermissionError(
                f"Tool {name!r} is outside this position's allowed tools: {allowed}"
            )
        spec = self._tools.get(name)
        if not spec:
            raise KeyError(f"Tool {name!r} is not registered.")
        return spec.fn(arguments or {})
