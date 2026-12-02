"""Tests for the file/shell tools and local CLI detection."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from monarchagents.tools import ToolRegistry
from monarchagents.tools.registry import outputs_root
from monarchagents.web import create_app


@pytest.fixture()
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("MONARCHAGENTS_OUTPUTS_DIR", str(tmp_path / "outputs"))
    return ToolRegistry()


def test_new_builtin_tools_are_registered(registry):
    names = {t.name for t in registry.list_tools()}
    assert {"web_search", "fetch_url", "write_file", "run_command"} <= names


def test_write_file_inside_workspace(registry, tmp_path):
    out = registry.execute("write_file", {"path": "reports/a.md", "content": "# hi"})
    target = tmp_path / "outputs" / "reports" / "a.md"
    assert target.read_text(encoding="utf-8") == "# hi"
    assert "Wrote" in out


def test_write_file_cannot_escape_workspace(registry):
    with pytest.raises(PermissionError):
        registry.execute("write_file", {"path": "../escape.txt", "content": "x"})
    with pytest.raises(PermissionError):
        registry.execute("write_file", {"path": "/tmp/escape.txt", "content": "x"})


def test_write_file_requires_path(registry):
    with pytest.raises(ValueError):
        registry.execute("write_file", {"path": "", "content": "x"})


def test_run_command_returns_output(registry):
    out = registry.execute("run_command", {"command": "echo monarch-ok"})
    assert "exit_code=0" in out
    assert "monarch-ok" in out


def test_run_command_reports_nonzero_exit(registry):
    out = registry.execute("run_command", {"command": "exit 3"})
    assert "exit_code=3" in out


def test_run_command_times_out(registry):
    out = registry.execute(
        "run_command", {"command": "sleep 3", "timeout_seconds": 1}
    )
    assert "timed out" in out


def test_new_tools_respect_position_allowlist(registry):
    with pytest.raises(PermissionError):
        registry.execute(
            "write_file",
            {"path": "a.txt", "content": "x"},
            allowed=["web_search"],
        )
    with pytest.raises(PermissionError):
        registry.execute(
            "run_command", {"command": "echo hi"}, allowed=["web_search"]
        )


def test_outputs_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("MONARCHAGENTS_OUTPUTS_DIR", str(tmp_path / "custom"))
    assert outputs_root() == (tmp_path / "custom").resolve()


def test_cli_detection_endpoint(tmp_path):
    app = create_app(db_path=tmp_path / "monarch.sqlite")
    client = TestClient(app)
    res = client.get("/api/cli-detection")
    assert res.status_code == 200
    clis = res.json()["clis"]
    assert {c["kind"] for c in clis} == {"claude_code", "codex", "gemini_cli"}
    for entry in clis:
        assert isinstance(entry["found"], bool)
        assert entry["binary"] in {"claude", "codex", "gemini"}
        if entry["found"]:
            assert entry["path"]
