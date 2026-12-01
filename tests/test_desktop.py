"""Tests for desktop launcher helpers."""

from __future__ import annotations

from pathlib import Path

from monarchagents.desktop import default_desktop_data_dir, find_available_port, launch_desktop


def test_default_desktop_data_dir_respects_env(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "custom-data"
    monkeypatch.setenv("MONARCH_DATA_DIR", str(target))
    assert default_desktop_data_dir() == target


def test_find_available_port_returns_valid_port() -> None:
    port = find_available_port("127.0.0.1", preferred=0)
    assert 1 <= port <= 65535


def test_launch_desktop_headless(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MONARCH_DATA_DIR", str(tmp_path / "app-data"))
    db_path = tmp_path / "app-data" / "monarch.sqlite"
    port = find_available_port("127.0.0.1", preferred=0)
    rc = launch_desktop(host="127.0.0.1", port=port, db_path=db_path, headless=True)
    assert rc == 0
    assert db_path.is_file()
