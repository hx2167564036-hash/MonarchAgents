"""CLI adapters for local coding agents (Claude Code, Codex, Gemini CLI)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .base import AgentResult

CLI_BINARIES = {"claude_code": "claude", "codex": "codex", "gemini_cli": "gemini"}


def _extra_search_dirs() -> list[Path]:
    """Well-known install dirs a GUI-launched process may lack on PATH.

    Apps started from Finder/Dock on macOS inherit a minimal PATH
    (``/usr/bin:/bin:/usr/sbin:/sbin``), so CLIs installed via Homebrew,
    npm or a user-local prefix are invisible to ``shutil.which`` even
    though they run fine from a terminal. These directories are the
    fallback search space; ones that do not exist are skipped quietly.
    """
    home = Path.home()
    dirs = [
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        home / ".local" / "bin",
        home / "bin",
        home / ".npm-global" / "bin",
        home / ".volta" / "bin",
    ]
    # nvm keeps one bin dir per installed node version.
    nvm_versions = home / ".nvm" / "versions" / "node"
    if nvm_versions.is_dir():
        dirs.extend(
            sorted(p / "bin" for p in nvm_versions.iterdir() if p.is_dir())
        )
    # npm's default global prefix on Windows is %APPDATA%\npm.
    appdata = os.environ.get("APPDATA")
    if appdata:
        dirs.append(Path(appdata) / "npm")
    return dirs


def _candidate_files(directory: Path, binary: str) -> list[Path]:
    if os.name == "nt":
        exts = (os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD").split(";")
        names = [binary]
        for ext in exts:
            ext = ext.strip()
            if ext and not binary.lower().endswith(ext.lower()):
                names.append(binary + ext)
        return [directory / name for name in names]
    return [directory / binary]


def _is_runnable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if os.name == "nt":
        return True
    return os.access(path, os.X_OK)


def resolve_cli_binary(binary: str) -> str | None:
    """Resolve a CLI binary name to an absolute path, or None.

    The process PATH wins (``shutil.which``); well-known install
    directories are the fallback, so detection and dispatch find the
    same binary a terminal would even when the app was launched with
    a minimal GUI PATH.
    """
    hit = shutil.which(binary)
    if hit:
        return hit
    for directory in _extra_search_dirs():
        if not directory.is_dir():
            continue
        for candidate in _candidate_files(directory, binary):
            if _is_runnable_file(candidate):
                return str(candidate)
    return None


def _probe_version(path: str) -> str | None:
    """Run ``<path> --version`` and return its first output line.

    Returns None unless the process exits 0 with non-empty output: a
    leftover shim (e.g. an npm ``claude.cmd`` whose target was removed)
    still resolves on PATH but is not a working install.
    """
    if os.name == "nt" and path.lower().endswith((".cmd", ".bat")):
        cmd = ["cmd", "/c", path, "--version"]
    else:
        cmd = [path, "--version"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    text = (proc.stdout or proc.stderr or "").strip()
    if not text:
        return None
    return text.splitlines()[0].strip() or None


def detect_clis() -> list[dict[str, Any]]:
    """Detect locally installed agent CLIs by actually running them.

    An entry is ``found`` only when the resolved binary runs
    ``--version`` successfully. A PATH hit that fails the probe is
    reported with ``stale=True`` (leftover file, likely uninstalled)
    instead of being mistaken for an install.
    """
    results: list[dict[str, Any]] = []
    for kind, binary in CLI_BINARIES.items():
        path = resolve_cli_binary(binary)
        version = _probe_version(path) if path else None
        results.append(
            {
                "kind": kind,
                "binary": binary,
                "found": version is not None,
                "path": path,
                "version": version,
                "stale": bool(path) and version is None,
            }
        )
    return results


def _build_command(cli_kind: str, prompt: str, binary: str | None = None) -> list[str]:
    if cli_kind == "claude_code":
        return [
            binary or "claude",
            "--print",
            "--output-format",
            "stream-json",
            "--verbose",
            prompt,
        ]
    if cli_kind == "codex":
        return [binary or "codex", "exec", "--json", prompt]
    if cli_kind == "gemini_cli":
        return [binary or "gemini", "-p", prompt, "--output-format", "json"]
    raise ValueError(f"Unsupported CLI adapter: {cli_kind!r}")


def parse_cli_output(
    cli_kind: str, stdout: str
) -> tuple[str, list[dict[str, Any]], int | None, int | None]:
    """Parse structured JSON / stream-json output from supported CLIs."""
    events: list[dict[str, Any]] = []
    in_tok: int | None = None
    out_tok: int | None = None
    text_parts: list[str] = []

    if cli_kind == "gemini_cli":
        try:
            data = json.loads(stdout.strip() or "{}")
            if isinstance(data, dict):
                events.append(data)
                resp = str(data.get("response") or data.get("text") or "")
                stats = data.get("stats") or {}
                if isinstance(stats, dict):
                    in_tok = stats.get("input_tokens")
                    out_tok = stats.get("output_tokens")
                if resp:
                    return resp, events, in_tok, out_tok
        except json.JSONDecodeError:
            pass
        return stdout.strip(), events, None, None

    # stream-json / jsonl for claude_code and codex
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            text_parts.append(line)
            continue
        if not isinstance(ev, dict):
            continue
        events.append(ev)
        if cli_kind == "claude_code":
            if ev.get("type") == "result" and ev.get("result"):
                text_parts.append(str(ev["result"]))
            elif ev.get("type") == "assistant":
                msg = ev.get("message") or {}
                for block in msg.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(str(block.get("text") or ""))
            usage = ev.get("usage")
            if isinstance(usage, dict):
                in_tok = usage.get("input_tokens", in_tok)
                out_tok = usage.get("output_tokens", out_tok)
        elif cli_kind == "codex":
            if ev.get("type") == "item.completed":
                item = ev.get("item") or {}
                if isinstance(item, dict) and item.get("text"):
                    text_parts.append(str(item["text"]))
            elif ev.get("message"):
                text_parts.append(str(ev["message"]))
            usage = ev.get("usage")
            if isinstance(usage, dict):
                in_tok = usage.get("input_tokens", in_tok)
                out_tok = usage.get("output_tokens", out_tok)

    content = "\n".join(p for p in text_parts if p).strip() or stdout.strip()
    return content, events, in_tok, out_tok


def _summarize_cli_error(err: str, limit: int = 300) -> str:
    """One readable line from a CLI's stderr wall.

    CLIs repeat the same error many times (retries, websocket reconnects);
    surfacing the raw wall of log text helps nobody. Pick the first
    error-ish line and cap its length.
    """
    lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
    if not lines:
        return "unknown error"
    pick = next(
        (ln for ln in lines if "error" in ln.lower() or "failed" in ln.lower()),
        lines[0],
    )
    return pick if len(pick) <= limit else pick[: limit - 1] + "…"


class CLIAdapter:
    """Subprocess-based adapter for local CLI agents."""

    def __init__(self, cli_kind: str, binary: str | None = None) -> None:
        if cli_kind not in ("claude_code", "codex", "gemini_cli"):
            raise ValueError(f"Unsupported CLI adapter: {cli_kind!r}")
        self.cli_kind = cli_kind
        self.binary = binary

    def dispatch(
        self, prompt: str, *, cwd: str | None = None, timeout: int = 180
    ) -> AgentResult:
        # Resolve through the same search detect_clis uses: an explicit
        # config binary is respected as-is, otherwise the bare name is
        # resolved to an absolute path so a GUI-launched process with a
        # minimal PATH can still exec CLIs installed outside it.
        binary = self.binary or resolve_cli_binary(CLI_BINARIES[self.cli_kind])
        cmd = _build_command(self.cli_kind, prompt, binary)
        started = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        seconds = time.perf_counter() - started
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            raise RuntimeError(f"{self.cli_kind} failed: {_summarize_cli_error(err)}")
        content, events, in_tok, out_tok = parse_cli_output(self.cli_kind, proc.stdout)
        return AgentResult(
            content=content,
            model=f"cli/{self.cli_kind}",
            seconds=round(seconds, 3),
            input_tokens=in_tok,
            output_tokens=out_tok,
            events=events,
        )
