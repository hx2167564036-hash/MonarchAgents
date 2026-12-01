"""LangGraph orchestration for ResearchCrew.

Flow::

    START -> Planner -> Researchers (parallel, one per sub-task)
          -> Writer -> Critic -> Writer (revise, at most max_revisions) or END

The fan-out from Planner to the Researchers uses ``Send``: one Researcher
instance runs per sub-task, in parallel. LangGraph waits for all of them
before the Writer runs (fan-in). After the Critic, a conditional edge either
loops back to the Writer for a revision round or ends the run.

The loaded ``config.yaml`` dict is bound into every node with
``functools.partial`` so each role resolves its own model from it (see
:func:`researchcrew.llm.get_llm_for_role`). Pass a LangGraph checkpointer
(e.g. ``SqliteSaver``) to :func:`build_graph` to persist every step, so a
run can be interrupted and later resumed with the same ``thread_id``.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents import (
    critic_node,
    fact_checker_node,
    planner_node,
    researcher_node,
    translator_node,
    writer_node,
)
from .state import ResearchState


def _fan_out_to_researchers(state: ResearchState) -> list[Send]:
    """One Researcher instance per planned sub-task."""
    return [
        Send("researcher", {"subtask": subtask}) for subtask in state.get("plan", [])
    ]


def _decide_after_critique(state: ResearchState) -> str:
    """Route back to the Writer for a revision, or finish."""
    return "revise" if state.get("needs_revision") else "finish"


def build_graph(
    config: dict | None = None,
    checkpointer: Any | None = None,
    interrupt_before: list[str] | None = None,
) -> StateGraph:
    """Build and compile the ResearchCrew graph.

    Args:
        config: the loaded ``config.yaml`` dict (per-role models, fallback,
            temperature). ``None`` means "top-level defaults / env vars".
        checkpointer: a LangGraph checkpointer (e.g. ``SqliteSaver``) that
            persists every step; without one the run is not resumable.
        interrupt_before: node names to pause before (used by tests to
            prove a run can be stopped mid-flight and resumed).
    """
    cfg = config or {}
    use_fact_checker = bool(cfg.get("fact_check"))
    use_translator = bool((cfg.get("target_language") or "").strip())

    graph = StateGraph(ResearchState)
    graph.add_node("planner", partial(planner_node, app_config=config))
    graph.add_node("researcher", partial(researcher_node, app_config=config))
    graph.add_node("writer", partial(writer_node, app_config=config))
    graph.add_node("critic", partial(critic_node, app_config=config))
    if use_fact_checker:
        graph.add_node("fact_checker", partial(fact_checker_node, app_config=config))
    if use_translator:
        graph.add_node("translator", partial(translator_node, app_config=config))

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", _fan_out_to_researchers, ["researcher"])
    graph.add_edge("researcher", "writer")
    if use_fact_checker:
        graph.add_edge("writer", "fact_checker")
        graph.add_edge("fact_checker", "critic")
    else:
        graph.add_edge("writer", "critic")

    finish_target = "translator" if use_translator else END
    graph.add_conditional_edges(
        "critic",
        _decide_after_critique,
        {"revise": "writer", "finish": finish_target},
    )
    if use_translator:
        graph.add_edge("translator", END)
    return graph.compile(
        checkpointer=checkpointer, interrupt_before=interrupt_before
    )
