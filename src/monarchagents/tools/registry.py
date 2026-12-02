"""Unified ToolRegistry for built-in tools, MCP tools, and GitHub skills."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from researchcrew.tools import fetch_url, search_web


def outputs_root() -> Path:
    """Workspace directory API ministers may write to / run commands in.

    Defaults to ``runs/outputs`` under the current directory; override
    with the ``MONARCHAGENTS_OUTPUTS_DIR`` environment variable.
    """
    env = os.environ.get("MONARCHAGENTS_OUTPUTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "runs" / "outputs").resolve()


def _write_file(args: dict[str, Any]) -> str:
    rel = str(args.get("path") or "").strip()
    content = str(args.get("content") or "")
    if not rel:
        raise ValueError("write_file requires a non-empty 'path'.")
    root = outputs_root()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise PermissionError(
            f"write_file path escapes the outputs workspace: {rel!r}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content.encode('utf-8'))} bytes to {target}"


def _run_command(args: dict[str, Any]) -> str:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        raise ValueError("run_command requires a non-empty 'command'.")
    timeout = min(max(int(args.get("timeout_seconds") or 30), 1), 120)
    root = outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(root),
        )
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s: {cmd}"
    out = (proc.stdout or "") + (proc.stderr or "")
    return f"exit_code={proc.returncode}\n{out[:4000]}"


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
        self.register(
            ToolSpec(
                name="write_file",
                description=(
                    "Write a text file (the deliverable) into the outputs "
                    "workspace. The path is relative to the workspace and "
                    "cannot escape it."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the outputs workspace",
                        },
                        "content": {
                            "type": "string",
                            "description": "Full text content of the file",
                        },
                    },
                    "required": ["path", "content"],
                },
                fn=_write_file,
                source="builtin",
            )
        )
        self.register(
            ToolSpec(
                name="run_command",
                description=(
                    "Run a shell command inside the outputs workspace and "
                    "return its exit code and output (truncated). Powerful: "
                    "only for positions whose allowed tools include it."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to run"},
                        "timeout_seconds": {"type": "integer", "default": 30},
                    },
                    "required": ["command"],
                },
                fn=_run_command,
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
