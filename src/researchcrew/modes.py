"""Run modes: presets for different token budgets.

One flag, ``--mode``, picks a preset and the whole run adjusts to it:
which models the roles use, how many sub-tasks the Planner makes, how
deep the search goes, how many revision rounds the Critic may ask for,
and whether escalation and capability-based routing are on.

- ``eco`` （省钱模式） — the cheapest model for every role, the fewest
  sub-tasks and search results, one revision round, no escalation and
  no routing. For a quick first look at a question.
- ``balanced`` （均衡模式） — the default. The configured per-role models,
  capability-based routing on, escalation on, two revision rounds. For
  most everyday research questions.
- ``quality`` （质量模式） — the strongest model writes and reviews,
  the deepest search, three revision rounds, routing and escalation on.
  For a report that matters.

``balanced`` matches the behavior of a run with no ``--mode`` flag at
all, so existing users see no change unless they opt into a mode.
"""

from __future__ import annotations

CORE_ROLES = ("planner", "researcher", "writer", "critic")

MODE_NAMES = ["eco", "balanced", "quality"]
DEFAULT_MODE = "balanced"

MODES: dict[str, dict] = {
    "eco": {
        "description": "最省 token：最便宜的模型、最少的子任务和检索，"
        "适合快速摸清一个问题的大概。",
        "chinese_name": "省钱模式",
        "max_revisions": 1,
        "max_subtasks": 3,
        "search_max_results": 3,
        "search_fetch_top_n": 1,
        "search_fetch_max_chars": 2000,
        "escalation": False,
        "routing": False,
        "model_policy": "cheapest",
    },
    "balanced": {
        "description": "默认：在成本和质量之间取平衡，"
        "适合大多数日常研究问题。",
        "chinese_name": "均衡模式",
        "max_revisions": 2,
        "max_subtasks": 5,
        "search_max_results": 5,
        "search_fetch_top_n": 3,
        "search_fetch_max_chars": 4000,
        "escalation": True,
        "routing": True,
        "model_policy": "configured",
    },
    "quality": {
        "description": "最看重质量：最强的模型写稿和评审、"
        "最深的检索、最多的修改轮次，适合重要的报告。",
        "chinese_name": "质量模式",
        "max_revisions": 3,
        "max_subtasks": 5,
        "search_max_results": 8,
        "search_fetch_top_n": 5,
        "search_fetch_max_chars": 8000,
        "escalation": True,
        "routing": True,
        "model_policy": "strongest",
    },
}


def get_mode(name: str) -> dict:
    """Return the preset dict for a mode name.

    Raises:
        ValueError: when the name is not one of ``MODE_NAMES``.
    """
    if name not in MODES:
        raise ValueError(
            f"Unknown mode: {name!r} (expected one of: {', '.join(MODE_NAMES)})"
        )
    return MODES[name]


def _pool_cost(entry: object) -> int:
    """A model-pool entry's cost tier (0-3; 0 = free/local), defaulting to 2."""
    if not isinstance(entry, dict):
        return 2
    try:
        cost = int(entry.get("cost", 2))
    except (TypeError, ValueError):
        return 2
    return max(0, min(3, cost))


def _cheapest_key(models_pool: dict) -> str | None:
    """The first cheapest usable model key in pool order, or None."""
    best_key: str | None = None
    best_cost: int | None = None
    for key, entry in models_pool.items():
        if not isinstance(entry, dict):
            continue
        if not entry.get("provider") or not entry.get("model"):
            continue
        cost = _pool_cost(entry)
        if best_cost is None or cost < best_cost:
            best_key, best_cost = key, cost
    return best_key


def _strongest_key(models_pool: dict) -> str | None:
    """The first most expensive usable model key in pool order, or None."""
    best_key: str | None = None
    best_cost: int | None = None
    for key, entry in models_pool.items():
        if not isinstance(entry, dict):
            continue
        if not entry.get("provider") or not entry.get("model"):
            continue
        cost = _pool_cost(entry)
        if best_cost is None or cost > best_cost:
            best_key, best_cost = key, cost
    return best_key


def resolve_model_overrides(
    model_policy: str,
    models_pool: dict | None,
    agents_config: dict | None,
) -> dict[str, dict[str, str]]:
    """Per-role ``{provider, model}`` overrides for a model policy.

    - ``"cheapest"`` — the cheapest model in the pool applies to all
      four roles (lowest cost; ties go to the first model in pool order).
    - ``"strongest"`` — the most expensive model in the pool applies to
      the writer and critic only; planner and researcher keep their
      configured models.
    - ``"configured"`` (or anything else) — no overrides; the configured
      per-role models are used as-is.

    An empty or missing pool means no overrides — never a crash — so a
    config without a ``models:`` section behaves exactly as before.
    ``agents_config`` is the ``agents:`` section of the config; it is
    accepted so callers can pass the whole config through, and is not
    needed to compute the overrides (the four standard roles apply).
    """
    if model_policy not in ("cheapest", "strongest"):
        return {}
    if not isinstance(models_pool, dict) or not models_pool:
        return {}
    if model_policy == "cheapest":
        key = _cheapest_key(models_pool)
        if key is None:
            return {}
        entry = models_pool[key]
        override = {
            "provider": str(entry["provider"]),
            "model": str(entry["model"]),
        }
        roles = list(CORE_ROLES)
        if isinstance(agents_config, dict):
            for role in agents_config:
                if role not in roles:
                    roles.append(role)
        return {role: dict(override) for role in roles}
    key = _strongest_key(models_pool)
    if key is None:
        return {}
    entry = models_pool[key]
    override = {
        "provider": str(entry["provider"]),
        "model": str(entry["model"]),
    }
    return {"writer": dict(override), "critic": dict(override)}
