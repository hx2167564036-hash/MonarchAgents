"""Release metadata contracts."""

from __future__ import annotations

import tomllib
from pathlib import Path

import researchcrew

ROOT = Path(__file__).resolve().parents[1]


def test_release_version_is_0_2_0_everywhere() -> None:
    """The published package and runtime must identify the same v0.2 release."""
    with (ROOT / "pyproject.toml").open("rb") as file:
        project_version = tomllib.load(file)["project"]["version"]

    assert project_version == "0.2.0"
    assert researchcrew.__version__ == project_version
