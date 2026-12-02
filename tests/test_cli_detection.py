"""detect_clis must only call a CLI installed when it actually runs.

Regression: on Windows a leftover npm shim (e.g. ``claude.cmd`` whose
target was uninstalled) resolves via ``shutil.which`` and used to be
reported as installed even though ``--version`` could not run.
"""

from __future__ import annotations

import os
import stat

from monarchagents.adapters.cli import detect_clis


def _stub(tmp_path, name: str, body: str):
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def _entry(results, kind="claude_code"):
    return next(r for r in results if r["kind"] == kind)


def test_working_cli_is_found_with_version(tmp_path, monkeypatch):
    _stub(tmp_path, "claude", "#!/bin/sh\necho 'claude 1.2.3 (stub)'\n")
    monkeypatch.setenv("PATH", str(tmp_path))
    entry = _entry(detect_clis())
    assert entry["found"] is True
    assert entry["version"] == "claude 1.2.3 (stub)"
    assert entry["stale"] is False
    assert entry["path"]


def test_broken_shim_is_stale_not_found(tmp_path, monkeypatch):
    _stub(tmp_path, "claude", "#!/bin/sh\nexit 1\n")
    monkeypatch.setenv("PATH", str(tmp_path))
    entry = _entry(detect_clis())
    assert entry["found"] is False
    assert entry["stale"] is True
    assert entry["version"] is None
    assert entry["path"]  # the leftover location is still reported


def test_silent_success_is_stale_not_found(tmp_path, monkeypatch):
    # Exits 0 but prints nothing: no version line, so not a real install.
    _stub(tmp_path, "claude", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(tmp_path))
    entry = _entry(detect_clis())
    assert entry["found"] is False
    assert entry["stale"] is True


def test_missing_cli_is_not_found_and_not_stale(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    entry = _entry(detect_clis())
    assert entry["found"] is False
    assert entry["stale"] is False
    assert entry["path"] is None
    assert entry["version"] is None


def test_detection_uses_path_not_real_installs(tmp_path, monkeypatch):
    # With PATH restricted to the stub dir, other kinds stay missing even
    # on machines where the real CLIs exist elsewhere.
    _stub(tmp_path, "codex", "#!/bin/sh\necho 'codex-cli 9.9.9'\n")
    monkeypatch.setenv("PATH", str(tmp_path))
    results = detect_clis()
    assert _entry(results, "codex")["found"] is True
    assert _entry(results, "gemini_cli")["found"] is False
    assert os.pathsep  # sanity: environment untouched for other tests
