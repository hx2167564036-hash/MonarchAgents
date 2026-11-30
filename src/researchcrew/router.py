"""Capability-based routing: pick the best model for each sub-task.

The Planner tags every sub-task with a difficulty (``easy`` / ``medium`` /
``hard``) and the capabilities it needs. The Router scores every model in
the ``models:`` pool from ``config.yaml`` and picks the best one, so a
simple fact lookup goes to a cheap model and a hard reasoning task goes
to a strong one. The Router is a pure function — no LLM call, no I/O —
so it is deterministic and easy to unit test.

Capability taxonomy (fixed; see the ``models:`` comments in
``config.yaml``):

- ``fact_lookup`` — simple fact retrieval
- ``general`` — general question answering
- ``analysis`` — reasoning and synthesis
- ``deep_reasoning`` — complex multi-step reasoning
- ``writing`` — high-quality prose
- ``multilingual`` — non-English proficiency
"""

from __future__ import annotations

# The fixed capability taxonomy. A sub-task's ``needs`` may only use
# these tags; unknown tags are ignored by the Router.
CAPABILITY_TAGS = frozenset(
    {
        "fact_lookup",
        "general",
        "analysis",
        "deep_reasoning",
        "writing",
        "multilingual",
    }
)

DIFFICULTY_LEVELS = ("easy", "medium", "hard")


def route_subtask(
    subtask: dict, models: dict | None, default_model: str
) -> str:
    """Pick a model key from ``models`` for one sub-task.

    Args:
        subtask: a dict with ``difficulty`` (``"easy"`` / ``"medium"`` /
            ``"hard"``) and ``needs`` (a list of capability tags).
        models: the ``models:`` registry from ``config.yaml``, mapping a
            model key to ``{"provider": ..., "model": ..., "cost": 1..3,
            "best_for": [...]}``.
        default_model: the model key to return when the registry is empty
            or no model covers any needed capability.

    Scoring: each needed capability a model covers is worth 10 points.
    The difficulty bonus is ``3 - cost`` for easy tasks (prefer cheap),
    ``cost`` for hard tasks (prefer strong), and 0 for medium tasks.
    The highest score wins; ties go to the cheaper model, and a tie on
    cost goes to the first model in registry order.
    """
    if not models:
        return default_model
    needs = [
        tag
        for tag in (subtask.get("needs") or [])
        if isinstance(tag, str) and tag in CAPABILITY_TAGS
    ]
    if not needs:
        needs = ["general"]
    difficulty = subtask.get("difficulty") or "medium"
    if difficulty not in DIFFICULTY_LEVELS:
        difficulty = "medium"

    best_key: str | None = None
    best_score: int | None = None
    best_cost: int | None = None
    for key, spec in models.items():
        if not isinstance(spec, dict):
            continue
        best_for = spec.get("best_for") or []
        coverage = sum(1 for tag in needs if tag in best_for)
        if coverage == 0:
            continue
        try:
            cost = int(spec.get("cost", 2))
        except (TypeError, ValueError):
            cost = 2
        cost = max(1, min(3, cost))
        if difficulty == "easy":
            bonus = 3 - cost
        elif difficulty == "hard":
            bonus = cost
        else:
            bonus = 0
        score = coverage * 10 + bonus
        if (
            best_score is None
            or score > best_score
            or (
                score == best_score
                and best_cost is not None
                and cost < best_cost
            )
        ):
            best_key, best_score, best_cost = key, score, cost
    return best_key if best_key is not None else default_model
