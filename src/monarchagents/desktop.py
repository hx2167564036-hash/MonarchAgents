"""Desktop application launcher for MonarchAgents (macOS & Windows)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from .web import create_app


def default_desktop_data_dir() -> Path:
    """Return a writable per-user data directory for the desktop app."""
    override = os.environ.get("MONARCH_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "MonarchAgents"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "MonarchAgents"
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "MonarchAgents"


def find_available_port(host: str = "127.0.0.1", preferred: int = 8000) -> int:
    """Return *preferred* if bindable, otherwise an OS-assigned free localhost port."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return preferred


def _ensure_stdio(data_dir: Path) -> None:
    """Redirect None stdout/stderr (common in windowed PyInstaller apps) to a log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(data_dir / "desktop.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    if sys.stdout is None:
        sys.stdout = log_file
    if sys.stderr is None:
        sys.stderr = log_file


def _wait_for_server(host: str, port: int, timeout: float = 10.0) -> None:
    """Block until the local HTTP port accepts connections or timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((host, port)) == 0:
                return
        time.sleep(0.05)


def launch_desktop(
    host: str = "127.0.0.1",
    port: int | None = None,
    db_path: str | Path | None = None,
    headless: bool = False,
) -> int:
    """Start the local FastAPI server and open the MonarchAgents desktop window."""
    data_dir = default_desktop_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    _ensure_stdio(data_dir)

    load_dotenv()
    env_file = data_dir / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)

    resolved_db = Path(db_path) if db_path else (data_dir / "monarch.sqlite")
    chosen_port = port if port is not None else find_available_port(host, 8000)

    app = create_app(db_path=resolved_db)
    config = uvicorn.Config(
        app,
        host=host,
        port=chosen_port,
        log_level="warning",
        log_config=None,
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    _wait_for_server(host, chosen_port)

    url = f"http://{host}:{chosen_port}"
    if headless:
        server.should_exit = True
        server_thread.join(timeout=3.0)
        return 0

    try:
        import webview

        webview.create_window(
            "MonarchAgents",
            url,
            width=1360,
            height=880,
            min_size=(960, 640),
        )
        webview.start()
    except Exception:
        webbrowser.open(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        server.should_exit = True
        server_thread.join(timeout=3.0)
    return 0
