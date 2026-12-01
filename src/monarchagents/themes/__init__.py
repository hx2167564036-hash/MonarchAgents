"""Theme registry for MonarchAgents (multi-culture metaphor layer).

Internal logic and APIs always use neutral IDs (``monarch``, ``cabinet``,
``minister``, ``memorial``, ``appointments``). Every user-facing label and
visual palette is resolved through the active theme.
"""

from __future__ import annotations

from typing import Any

from .en_royal import THEME as EN_ROYAL
from .parliament import THEME as PARLIAMENT
from .zh_court import THEME as ZH_COURT

THEMES: dict[str, dict[str, Any]] = {
    "zh_court": ZH_COURT,
    "en_royal": EN_ROYAL,
    "parliament": PARLIAMENT,
}

DEFAULT_THEME = "zh_court"


def get_theme(theme_id: str | None = None) -> dict[str, Any]:
    """Return a theme dict by ID, falling back to ``DEFAULT_THEME``."""
    if theme_id and theme_id in THEMES:
        return THEMES[theme_id]
    return THEMES[DEFAULT_THEME]


def list_themes() -> list[dict[str, Any]]:
    """Return metadata + definitions for all registered themes."""
    return [
        {
            "id": tid,
            "name": theme["name"],
            "names": theme.get("names", {}),
            "language": theme["language"],
            "terms": theme["terms"],
            "translations": theme.get("translations", {}),
            "css_vars": theme["css_vars"],
            "assets": theme.get("assets", {}),
        }
        for tid, theme in THEMES.items()
    ]
