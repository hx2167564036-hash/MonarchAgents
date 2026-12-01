"""Court core: neutral state machine, positions, checklists, and acceptance."""

from __future__ import annotations

TASK_STATES = (
    "drafted",
    "clarifying",
    "awaiting_confirmation",
    "dispatched",
    "in_progress",
    "awaiting_acceptance",
    "rejected",
    "escalation_needed",
    "presented",
)

POSITION_STATUSES = ("active", "suspended", "dismissed")
