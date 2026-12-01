"""Shared state threaded through the ResearchCrew LangGraph workflow.

The graph is a TypedDict so LangGraph can merge node updates. ``findings``
uses an ``operator.add`` reducer: when several Researcher nodes run in
parallel, each one's finding is appended instead of overwriting the others.
"""

from __future__ import annotations

import operator
from typing import Annotated, NotRequired, TypedDict


class SubTask(TypedDict):
    """One sub-task produced by the Planner."""

    id: str
    title: str
    query: str
    description: str
    # How hard the sub-task is, as judged by the Planner: easy / medium /
    # hard. Used by the Router to pick a model from the ``models:`` pool.
    difficulty: str
    # Capability tags the sub-task needs, from the fixed taxonomy in
    # researchcrew.router (e.g. ["fact_lookup"] or ["deep_reasoning",
    # "analysis"]).
    needs: list[str]
    # The model key the Router assigned to this sub-task (a key of the
    # ``models:`` registry), or "" when routing did not happen — the
    # Researcher then uses the role's normal model.
    assigned_model: str
    # Optional task-specific persona/title assigned by the Coordinator
    # (e.g. "Security Auditor"); empty = use default Researcher role.
    assigned_role: NotRequired[str]


class Finding(TypedDict):
    """What a Researcher learned for one sub-task."""

    subtask_id: str
    subtask_title: str
    summary: str
    sources: list[str]


class UsageRecord(TypedDict):
    """One LLM call's cost/time record, for the end-of-run summary.

    ``input_tokens`` / ``output_tokens`` are ``None`` when the provider
    did not report usage (e.g. structured-output calls return a parsed
    object with no metadata) — never estimated or fabricated.
    """

    role: str
    model: str  # "provider/model", e.g. "deepseek/deepseek-chat"
    seconds: float  # wall-clock time of the node that made the call
    input_tokens: int | None
    output_tokens: int | None


class ResearchState(TypedDict):
    """State carried from node to node in the graph."""

    # The user's research question.
    question: str
    # Coordinator's organized requirement brief and division-of-labor note.
    brief: NotRequired[str]
    # The Planner's decomposition of the question.
    plan: list[SubTask]
    # Payload delivered to a single Researcher instance via Send (fan-out).
    subtask: NotRequired[SubTask]
    # Findings from all Researchers, accumulated via the add reducer.
    findings: Annotated[list[Finding], operator.add]
    # The Writer's current Markdown draft.
    draft: str
    # The Critic's latest review, as human-readable text.
    critique: str
    # Whether the Critic asked for another revision round.
    needs_revision: bool
    # How many revision rounds have been used so far.
    revision_count: int
    # Upper bound on revision rounds (from config).
    max_revisions: int
    # Per-node cost/time records, accumulated via the add reducer.
    usage: Annotated[list[UsageRecord], operator.add]
    # Escalation keys already used in this run ("researcher:<subtask_id>"
    # or "writer"), accumulated via the add reducer so each escalation
    # happens at most once per run.
    escalations: Annotated[list[str], operator.add]
    # The Critic's request that the next revision be written by a
    # stronger model (set by critic_node, consumed by writer_node).
    escalate_writer: bool
    # Optional Fact-checker report (populated when fact_check is enabled).
    fact_check: NotRequired[str]
    # Optional target language for the Translator node (empty = no translation).
    target_language: NotRequired[str]
