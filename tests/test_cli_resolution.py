"""Binary resolution must not depend on the launching process's PATH.

Regression: the packaged app launched from Finder on macOS inherits a
minimal PATH (/usr/bin:/bin:...), so CLIs installed in Homebrew,
~/.local/bin or npm-global directories were reported as not installed
on the agent page and could not be dispatched, even though they work
fine from a terminal. Resolution now falls back to well-known install
directories, and detection and dispatch share the same resolver.
"""

from __future__ import annotations

import stat

from monarchagents.adapters import cli as cli_mod
from monarchagents.adapters.cli import CLIAdapter, detect_clis, resolve_cli_binary


def _stub(dirpath, name: str, body: str):
    dirpath.mkdir(parents=True, exist_ok=True)
    p = dirpath / name
    p.write_text(body, encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def _entry(results, kind):
    return next(r for r in results if r["kind"] == kind)


def _isolate(monkeypatch, tmp_path, extra_dirs):
    """Empty PATH plus a controlled fallback dir list."""
    empty = tmp_path / "empty-path"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setattr(cli_mod, "_extra_search_dirs", lambda: list(extra_dirs))


def test_detect_finds_cli_in_extra_dir_when_path_misses_it(tmp_path, monkeypatch):
    extra = tmp_path / "homebrew-bin"
    stub = _stub(extra, "codex", "#!/bin/sh\necho 'codex-cli 3.4.5'\n")
    _isolate(monkeypatch, tmp_path, [extra])
    entry = _entry(detect_clis(), "codex")
    assert entry["found"] is True
    assert entry["version"] == "codex-cli 3.4.5"
    assert entry["path"] == str(stub)
    assert entry["stale"] is False


def test_resolve_gives_absolute_path_from_extra_dir(tmp_path, monkeypatch):
    extra = tmp_path / "local-bin"
    stub = _stub(extra, "gemini", "#!/bin/sh\necho 'gemini 0.1.0'\n")
    _isolate(monkeypatch, tmp_path, [extra])
    assert resolve_cli_binary("gemini") == str(stub)


def test_missing_everywhere_matches_old_behavior(tmp_path, monkeypatch):
    extra = tmp_path / "nothing-here"
    extra.mkdir()
    _isolate(monkeypatch, tmp_path, [extra])
    assert resolve_cli_binary("codex") is None
    entry = _entry(detect_clis(), "codex")
    assert entry["found"] is False
    assert entry["stale"] is False
    assert entry["path"] is None
    assert entry["version"] is None


def test_path_hit_wins_over_extra_dir(tmp_path, monkeypatch):
    on_path = tmp_path / "path-bin"
    _stub(on_path, "codex", "#!/bin/sh\necho 'codex-cli from-path'\n")
    extra = tmp_path / "extra-bin"
    _stub(extra, "codex", "#!/bin/sh\necho 'codex-cli from-extra'\n")
    monkeypatch.setenv("PATH", str(on_path))
    monkeypatch.setattr(cli_mod, "_extra_search_dirs", lambda: [extra])
    entry = _entry(detect_clis(), "codex")
    assert entry["found"] is True
    assert entry["version"] == "codex-cli from-path"
    assert entry["path"] == str(on_path / "codex")


def test_non_executable_in_extra_dir_is_ignored(tmp_path, monkeypatch):
    extra = tmp_path / "extra-bin"
    extra.mkdir()
    p = extra / "codex"
    p.write_text("#!/bin/sh\necho 'codex-cli 1.0'\n", encoding="utf-8")
    # Deliberately no exec bit: a data file with the right name is not
    # an install.
    _isolate(monkeypatch, tmp_path, [extra])
    assert resolve_cli_binary("codex") is None
    assert _entry(detect_clis(), "codex")["found"] is False


def test_dispatch_uses_resolved_absolute_path(tmp_path, monkeypatch):
    extra = tmp_path / "homebrew-bin"
    _stub(
        extra,
        "codex",
        "#!/bin/sh\n"
        "echo '{\"type\":\"item.completed\",\"item\":{\"text\":\"pong\"}}'\n",
    )
    _isolate(monkeypatch, tmp_path, [extra])
    # PATH has no codex: executing the bare name would fail, so a
    # successful dispatch proves the resolved absolute path was used.
    result = CLIAdapter("codex").dispatch("say pong", timeout=30)
    assert result.content == "pong"


def test_dispatch_with_explicit_binary_skips_resolution(tmp_path, monkeypatch):
    stub = _stub(
        tmp_path,
        "my-codex",
        "#!/bin/sh\n"
        "echo '{\"type\":\"item.completed\",\"item\":{\"text\":\"explicit\"}}'\n",
    )
    _isolate(monkeypatch, tmp_path, [])
    result = CLIAdapter("codex", binary=str(stub)).dispatch("hi", timeout=30)
    assert result.content == "explicit"
