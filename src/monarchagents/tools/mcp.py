"""Lightweight stdio JSON-RPC 2.0 MCP client for MonarchAgents."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from .registry import ToolRegistry, ToolSpec


class MCPClient:
    """Connects to a stdio MCP server to list and call tools."""

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.args = args or []
        self.env = env

    def _run_session(
        self, requests: list[dict[str, Any]], timeout: int = 30
    ) -> list[dict[str, Any]]:
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "monarchagents", "version": "0.1.0"},
            },
        }
        init_notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        payload = "\n".join(json.dumps(r) for r in [init_req, init_notif, *requests]) + "\n"

        proc = subprocess.run(
            [self.command, *self.args],
            input=payload,
            capture_output=True,
            text=True,
            env=self.env,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0 and not proc.stdout.strip():
            raise RuntimeError(f"MCP server failed: {proc.stderr.strip()}")

        responses: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if isinstance(msg, dict) and "id" in msg:
                    responses.append(msg)
            except json.JSONDecodeError:
                continue
        return responses

    def list_tools(self) -> list[dict[str, Any]]:
        resps = self._run_session(
            [{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}]
        )
        for msg in resps:
            if msg.get("id") == 2:
                if "error" in msg:
                    raise RuntimeError(f"MCP tools/list error: {msg['error']}")
                return list((msg.get("result") or {}).get("tools") or [])
        return []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        resps = self._run_session(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments or {}},
                }
            ]
        )
        for msg in resps:
            if msg.get("id") == 2:
                if "error" in msg:
                    raise RuntimeError(f"MCP tools/call error: {msg['error']}")
                content = (msg.get("result") or {}).get("content") or []
                parts = [
                    str(c.get("text") or "")
                    for c in content
                    if isinstance(c, dict) and c.get("type") == "text"
                ]
                return "\n".join(parts) if parts else json.dumps(msg.get("result"))
        return ""


def register_mcp_tools(
    server_name: str,
    client: MCPClient,
    registry: ToolRegistry,
) -> list[str]:
    """Discover tools from an MCP server and register them in ``registry``."""
    registered: list[str] = []
    for tool in client.list_tools():
        raw_name = str(tool.get("name") or "")
        if not raw_name:
            continue
        reg_name = f"mcp_{server_name}_{raw_name}"
        registry.register(
            ToolSpec(
                name=reg_name,
                description=str(tool.get("description") or raw_name),
                parameters=tool.get("inputSchema")
                or {"type": "object", "properties": {}},
                fn=lambda args, n=raw_name, c=client: c.call_tool(n, args),
                source=f"mcp:{server_name}",
            )
        )
        registered.append(reg_name)
    return registered
