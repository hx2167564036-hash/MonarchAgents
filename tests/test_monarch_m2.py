"""M2 tests: ToolRegistry permissions, GitHub skills installer, MCP stdio client, API tool loop."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from monarchagents.adapters import APIAdapter
from monarchagents.tools import MCPClient, SkillManager, ToolRegistry, ToolSpec, register_mcp_tools
from monarchagents.web import create_app


def test_tool_registry_enforces_position_allowlist():
    reg = ToolRegistry(include_builtins=False)
    reg.register(
        ToolSpec(
            name="allowed_tool",
            description="Safe tool",
            parameters={"type": "object", "properties": {}},
            fn=lambda args: f"ok:{args.get('x', '')}",
        )
    )
    reg.register(
        ToolSpec(
            name="restricted_tool",
            description="Restricted",
            parameters={"type": "object", "properties": {}},
            fn=lambda _args: "secret",
        )
    )

    assert reg.execute("allowed_tool", {"x": "1"}, allowed=["allowed_tool"]) == "ok:1"
    with pytest.raises(PermissionError):
        reg.execute("restricted_tool", {}, allowed=["allowed_tool"])


def test_github_skill_installer_from_local_git_repo(tmp_path):
    # Create a real local git repository containing a SKILL.md
    repo = tmp_path / "sample-skill-repo"
    repo.mkdir()
    (repo / "SKILL.md").write_text(
        "---\nname: code-auditor\ndescription: Audits code quality.\n---\n\n# Steps\nCheck lint.",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "SKILL.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    reg = ToolRegistry(include_builtins=False)
    mgr = SkillManager(skills_dir=tmp_path / "skills", registry=reg)
    installed = mgr.install_from_github(str(repo))
    assert len(installed) == 1
    assert installed[0]["name"] == "code-auditor"
    assert reg.get("skill_code-auditor") is not None

    out = reg.execute("skill_code-auditor", {"task": "review main.py"})
    assert "Check lint." in out

    # Toggle off removes from registry; toggle on restores
    mgr.set_enabled("code-auditor", False)
    assert reg.get("skill_code-auditor") is None
    mgr.set_enabled("code-auditor", True)
    assert reg.get("skill_code-auditor") is not None


def test_mcp_stdio_client_real_subprocess(tmp_path):
    # Spin up a tiny real Python stdio JSON-RPC MCP server
    server_py = tmp_path / "mini_mcp.py"
    server_py.write_text(
        """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05"}}
        print(json.dumps(resp), flush=True)
    elif method == "tools/list":
        tool = {
            "name": "ping",
            "description": "Ping tool",
            "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}},
        }
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": [tool]}}), flush=True)
    elif method == "tools/call":
        arg = req["params"]["arguments"].get("msg", "")
        res = {"content": [{"type": "text", "text": f"pong:{arg}"}]}
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}), flush=True)
""",
        encoding="utf-8",
    )
    reg = ToolRegistry(include_builtins=False)
    client = MCPClient(sys.executable, [str(server_py)])
    names = register_mcp_tools("demo", client, reg)
    assert names == ["mcp_demo_ping"]
    assert reg.execute("mcp_demo_ping", {"msg": "hi"}) == "pong:hi"


def test_api_adapter_multi_turn_tool_loop(monkeypatch):
    calls: list[int] = []

    class _BoundLLM:
        def invoke(self, messages):  # noqa: ARG002
            calls.append(1)
            if len(calls) == 1:
                return SimpleNamespace(
                    content="",
                    tool_calls=[{"id": "tc1", "name": "echo", "args": {"text": "world"}}],
                    usage_metadata={"input_tokens": 10, "output_tokens": 5},
                )
            return SimpleNamespace(
                content="Final answer using echo: hello world",
                tool_calls=[],
                usage_metadata={"input_tokens": 20, "output_tokens": 12},
            )

    class _FakeLLM:
        def bind_tools(self, schemas):  # noqa: ARG002
            return _BoundLLM()

    monkeypatch.setattr("monarchagents.adapters.api.get_llm", lambda **k: _FakeLLM())

    reg = ToolRegistry(include_builtins=False)
    reg.register(
        ToolSpec(
            name="echo",
            description="Echo text",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
            fn=lambda args: f"hello {args['text']}",
        )
    )
    logged: list[str] = []
    res = APIAdapter("deepseek", "deepseek-chat").dispatch(
        "Say hi",
        tools=reg,
        on_tool_call=lambda n, a, o: logged.append(f"{n}:{o}"),
    )
    assert "hello world" in res.content
    assert res.input_tokens == 30
    assert res.output_tokens == 17
    assert logged == ["echo:hello world"]


def test_m2_web_endpoints_tools_and_skills(tmp_path):
    app = create_app(db_path=tmp_path / "monarch.sqlite")
    client = TestClient(app)

    tools_res = client.get("/api/tools")
    assert tools_res.status_code == 200
    names = {t["name"] for t in tools_res.json()["tools"]}
    assert {"web_search", "fetch_url"} <= names

    skills_res = client.get("/api/skills")
    assert skills_res.status_code == 200
    assert skills_res.json()["skills"] == []
