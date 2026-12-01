"""GitHub Skills installer and manager for MonarchAgents."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .registry import ToolRegistry, ToolSpec

DEFAULT_SKILLS_DIR = Path("runs") / "skills"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _parse_skill_md(skill_md: Path) -> tuple[str, str, str]:
    """Parse ``SKILL.md`` frontmatter ``(name, description, body)``."""
    raw = skill_md.read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.DOTALL)
    if match:
        meta = yaml.safe_load(match.group(1)) or {}
        name = str(meta.get("name") or skill_md.parent.name)
        desc = str(meta.get("description") or f"Skill {name}")
        return name, desc, match.group(2).strip()
    return skill_md.parent.name, f"Skill {skill_md.parent.name}", raw.strip()


def _sanitize_tool_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", name).strip("_")
    return f"skill_{slug or 'custom'}"


class SkillManager:
    """Installs skills from GitHub repos and registers them in ToolRegistry."""

    def __init__(
        self,
        skills_dir: Path | str = DEFAULT_SKILLS_DIR,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.skills_dir = Path(skills_dir)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.skills_dir / "skills.json"
        self.registry = registry
        self._sync_registry()

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.exists():
            return {}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_index(self, data: dict[str, dict[str, Any]]) -> None:
        self.index_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _register_skill_in_registry(self, entry: dict[str, Any]) -> None:
        if not self.registry:
            return
        tool_name = entry["tool_name"]
        if not entry.get("enabled", True):
            self.registry.unregister(tool_name)
            return
        skill_md = Path(entry["skill_md_path"])
        _, desc, body = _parse_skill_md(skill_md)
        self.registry.register(
            ToolSpec(
                name=tool_name,
                description=f"{desc} (GitHub skill: {entry['name']})",
                parameters={
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "What to apply this skill to",
                        }
                    },
                },
                fn=lambda args, b=body, n=entry["name"]: (
                    f"[Skill: {n}]\nTask: {args.get('task', '')}\n\nInstructions:\n{b[:3000]}"
                ),
                source="skill",
                metadata={"repo_url": entry.get("repo_url", "")},
            )
        )

    def _sync_registry(self) -> None:
        if not self.registry:
            return
        for entry in self._load_index().values():
            if Path(entry.get("skill_md_path", "")).exists():
                self._register_skill_in_registry(entry)

    def list_skills(self) -> list[dict[str, Any]]:
        return list(self._load_index().values())

    def install_from_github(self, repo_url: str) -> list[dict[str, Any]]:
        """Clone a GitHub skill repo (or local git URL) and register its SKILL.md(s)."""
        repo_url = repo_url.strip()
        if not repo_url:
            raise ValueError("repo_url must not be empty")
        repo_slug = re.sub(
            r"[^a-zA-Z0-9_-]", "_", repo_url.rstrip("/").split("/")[-1].removesuffix(".git")
        )
        target_dir = self.skills_dir / (repo_slug or "skill_repo")
        if target_dir.exists():
            shutil.rmtree(target_dir)

        proc = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git clone failed: {(proc.stderr or proc.stdout).strip()}")

        skill_files = sorted(target_dir.rglob("SKILL.md"))
        if not skill_files:
            raise ValueError(f"No SKILL.md found in {repo_url!r}")

        index = self._load_index()
        installed: list[dict[str, Any]] = []
        for skill_md in skill_files:
            name, desc, _ = _parse_skill_md(skill_md)
            tool_name = _sanitize_tool_name(name)
            entry = {
                "name": name,
                "tool_name": tool_name,
                "description": desc,
                "repo_url": repo_url,
                "skill_md_path": str(skill_md),
                "enabled": True,
                "installed_at": _now_iso(),
            }
            index[name] = entry
            self._register_skill_in_registry(entry)
            installed.append(entry)

        self._save_index(index)
        return installed

    def set_enabled(self, name: str, enabled: bool) -> dict[str, Any]:
        index = self._load_index()
        if name not in index:
            raise KeyError(f"Skill {name!r} is not installed")
        index[name]["enabled"] = bool(enabled)
        self._save_index(index)
        self._register_skill_in_registry(index[name])
        return index[name]
