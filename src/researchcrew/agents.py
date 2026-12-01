"""The four agent node functions.

Each node takes the shared :class:`~researchcrew.state.ResearchState` and
returns a partial state update. An ``app_config`` dict (the loaded
``config.yaml``) is bound into each node by :func:`graph.build_graph`
via ``functools.partial``; nodes read their own role's model and the
fallback config from it, and fall back to the top-level defaults when
``app_config`` is ``None``.

- :func:`planner_node` — decomposes the question into sub-tasks.
- :func:`researcher_node` — searches the web for one sub-task (runs in
  parallel with the other researchers via ``Send``). After the first
  summary it asks whether the evidence was too thin, contradictory, or
  complex; if so, and an escalation model is configured, the summary is
  redone by the stronger model (once per sub-task).
- :func:`writer_node` — synthesizes all findings into a Markdown report.
  When the Critic asked for a stronger writer, or the Writer already
  escalated in an earlier round, the draft is written by the escalation
  model instead of the role's normal model.
- :func:`critic_node` — reviews the draft and asks for a revision round,
  at most ``max_revisions`` times. It can also ask for the next revision
  to be written by a stronger model (``escalate_writer``).

Every node records one :class:`~researchcrew.state.UsageRecord` (role,
model, wall-clock seconds, token counts when the provider reports them)
so the CLI can print a cost/time summary at the end of the run.
"""

from __future__ import annotations

import os
import time
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .llm import (
    get_escalation_llm,
    get_llm_by_key,
    get_llm_for_role,
    invoke_with_fallback,
    resolve_escalation_model,
    resolve_model_by_key,
    resolve_role_model,
)
from .router import CAPABILITY_TAGS, DIFFICULTY_LEVELS, route_subtask
from .state import Finding, ResearchState, SubTask, UsageRecord
from .tools import fetch_url, search_web


class PlanItem(BaseModel):
    """One sub-task, as structured output from the Planner."""

    title: str = Field(description="Short title of the sub-task")
    query: str = Field(description="Web search query for this sub-task")
    description: str = Field(description="What this sub-task should find out")
    difficulty: str = Field(
        default="medium",
        description="How hard the sub-task is: easy, medium, or hard",
    )
    needs: list[str] = Field(
        default_factory=lambda: ["general"],
        description="Capability tags the sub-task needs (1-2 from the "
        "documented taxonomy: fact_lookup, general, analysis, "
        "deep_reasoning, writing, multilingual)",
    )
    assigned_role: str = Field(
        default="",
        description="Optional tailored role title for this sub-task "
        "(e.g. 'Architecture Analyst', 'Security Auditor'); leave empty "
        "to use the default Researcher role.",
    )

    @field_validator("difficulty", mode="before")
    @classmethod
    def _normalize_difficulty(cls, value: object) -> str:
        """Unknown difficulty values fall back to medium, never crash."""
        if isinstance(value, str) and value.strip().lower() in DIFFICULTY_LEVELS:
            return value.strip().lower()
        return "medium"

    @field_validator("needs", mode="before")
    @classmethod
    def _normalize_needs(cls, value: object) -> list[str]:
        """Keep only known capability tags (at most 2); default to general."""
        if isinstance(value, list):
            kept = [
                tag.strip().lower()
                for tag in value
                if isinstance(tag, str) and tag.strip().lower() in CAPABILITY_TAGS
            ]
            if kept:
                return kept[:2]
        return ["general"]


class Plan(BaseModel):
    """The Planner's decomposition of the research question."""

    brief: str = Field(
        default="",
        description="1-2 sentence organized requirement brief and division-of-labor "
        "summary from the Coordinator to the team.",
    )
    subtasks: list[PlanItem] = Field(
        description="The sub-tasks (count set by the run mode)"
    )


class Critique(BaseModel):
    """The Critic's verdict on a draft, as structured output."""

    needs_revision: bool = Field(
        description="True when the draft has gaps or errors worth fixing"
    )
    issues: list[str] = Field(
        default_factory=list, description="Concrete problems found in the draft"
    )
    suggestions: list[str] = Field(
        default_factory=list, description="How to fix each issue"
    )
    escalate_writer: bool = Field(
        default=False,
        description="True when the next revision should be written by a "
        "stronger model. Only for deep problems (missing key angles, "
        "unsupported claims, confused structure), never for surface fixes.",
    )


class FactCheckResult(BaseModel):
    """Structured output from the Fact-checker."""

    verified_claims: list[str] = Field(
        default_factory=list,
        description="Key claims in the draft directly supported by the findings.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims, numbers, or citations in the draft not supported by findings.",
    )
    summary: str = Field(
        default="",
        description="Brief overall fact-check verdict.",
    )


class EscalationJudgment(BaseModel):
    """Whether a step should be redone by a stronger model."""

    needs_stronger_model: bool = Field(
        description="True when the evidence is thin, contradictory, or too "
        "complex for a reliable summary"
    )
    reason: str = Field(description="One sentence explaining the verdict")


PLANNER_PROMPT = """You are the Team Coordinator (Lead) of a multi-agent \
research team. First organize the user's request into a concise 1-2 sentence \
`brief` explaining the goal and division of labor. Then break the request \
into {count_phrase} that together answer it. Each sub-task needs a clear \
title, a web search query, a one-sentence description of what it should find \
out, and optionally an `assigned_role` (a tailored specialist title for the \
worker on this sub-task, e.g. "Benchmark Analyst" or "Architecture Reviewer", \
or empty for the default Researcher role). Cover different angles and avoid \
overlap between sub-tasks.

For each sub-task also judge its difficulty (easy, medium, or hard) and \
which capabilities it needs, using only these tags: fact_lookup (simple \
fact retrieval), general (general question answering), analysis (reasoning \
and synthesis), deep_reasoning (complex multi-step reasoning), writing \
(high-quality prose), multilingual (non-English proficiency). Pick 1-2 \
tags per sub-task. A simple fact lookup is easy; a comparison or synthesis \
is medium; a task needing careful multi-step reasoning is hard.

Research question: {question}"""

RESEARCHER_PROMPT = """You are a Researcher on a research team. Your sub-task is:

Title: {title}
What to find out: {description}

Here is what the web search returned:

{evidence}

Write a concise summary of what you found for this sub-task (about 150-250 \
words). Stick to what the evidence actually says, quote numbers carefully, \
and do not invent facts. If the evidence is thin or contradictory, say so \
plainly instead of filling the gap."""

WRITER_PROMPT = """You are the Writer of a research team. Turn the research \
findings below into a structured Markdown report that answers the original \
question.

Research question: {question}

Findings:
{findings}

{critique_block}
Rules:
- Start with a short summary (2-3 sentences), then sections with headings.
- Keep every claim traceable: put source URLs in a "Sources" section at the \
end, one per finding, and mention in the text which finding a claim comes \
from only when it matters.
- Do not invent facts, numbers or sources. If the findings are thin on a \
point, say the evidence is limited.
- Write in the same language as the research question."""

CRITIC_PROMPT = """You are the Critic of a research team. Review the draft \
report below against the original question and the research findings. \
Flag concrete problems only: missing angles, claims the findings do not \
support, numbers or facts that look wrong, and unclear passages. Do not \
ask for a rewrite over style alone. If the draft is solid, say so.

Research question: {question}

Findings:
{findings}
{fact_check_block}
Draft:
{draft}"""

FACT_CHECKER_PROMPT = """You are the Fact-checker of a research team. Verify \
every factual claim, number, and source attribution in the draft below \
strictly against the retrieved findings. Flag any unsupported, exaggerated, \
or contradicted claims.

Findings:
{findings}

Draft:
{draft}"""

TRANSLATOR_PROMPT = """You are the Translator of a research team. Translate \
the Markdown research report below into {target_language}.

Rules:
- Preserve all Markdown headings, tables, bullet lists, and code blocks.
- Keep all source URLs, identifiers, and model/product names accurate and intact.
- Do not add, remove, or alter factual claims.

Report:
{draft}"""


ESCALATION_PROMPT = """You are judging whether a research summary should be \
redone by a stronger model. A stronger model costs more, so say yes only \
when there is a concrete problem with the evidence — it is thin, \
contradictory, or too complex for a reliable summary — not for style or \
minor polish.

Sub-task: {title}
What it should find out: {description}
Sources found: {source_count}

Summary produced from the evidence:
{summary}"""


def _search_max_results() -> int:
    return int(os.getenv("SEARCH_MAX_RESULTS", "5"))


def _max_subtasks(config: dict | None) -> int:
    """Upper bound on Planner sub-tasks, from the run mode (default 5)."""
    try:
        value = int((config or {}).get("max_subtasks", 5))
    except (TypeError, ValueError):
        return 5
    return max(1, value)


def _planner_count_phrase(max_subtasks: int) -> str:
    """How many sub-tasks the Planner prompt asks for.

    The eco mode caps the plan at 3, so the prompt asks for exactly 3;
    larger caps ask for a range up to the cap. Built from the config
    value, never hardcoded, so a future mode just changes the number.
    """
    if max_subtasks <= 3:
        noun = "sub-task" if max_subtasks == 1 else "sub-tasks"
        return f"exactly {max_subtasks} focused {noun}"
    return f"3 to {max_subtasks} focused sub-tasks"


def _fetch_top_n() -> int:
    return int(os.getenv("SEARCH_FETCH_TOP_N", "3"))


def _simplified_query(subtask: SubTask) -> str:
    """A shorter query for the search retry: the sub-task title, or the
    first 6 words of the original query when the title is empty."""
    title = (subtask.get("title") or "").strip()
    if title:
        return title
    query = (subtask.get("query") or "").strip()
    return " ".join(query.split()[:6])


def _fetch_max_chars() -> int:
    return int(os.getenv("SEARCH_FETCH_MAX_CHARS", "4000"))


def _custom_providers(config: dict | None) -> dict | None:
    """The ``custom_providers:`` section of the config, or None."""
    if not config:
        return None
    providers = config.get("custom_providers")
    return providers if isinstance(providers, dict) else None


def _fallback_config(config: dict | None) -> dict | None:
    """The ``fallback:`` section of the config, or None."""
    if not config:
        return None
    fallback = config.get("fallback")
    return fallback if isinstance(fallback, dict) else None


def _escalation_model_str(config: dict | None) -> str | None:
    """``"provider/model"`` for the escalation model, or None if disabled."""
    resolved = resolve_escalation_model(config)
    if resolved is None:
        return None
    return f"{resolved[0]}/{resolved[1]}"


def _extract_usage(response: Any) -> tuple[int | None, int | None]:
    """Read (input_tokens, output_tokens) from an LLM response, if reported.

    LangChain chat models expose usage in ``response.usage_metadata``
    (``input_tokens``/``output_tokens``) or in
    ``response.response_metadata["token_usage"]``
    (``prompt_tokens``/``completion_tokens``). Returns ``(None, None)``
    when neither is present — e.g. structured-output calls return a
    parsed object with no metadata. Tokens are never estimated.
    """
    if response is None:
        return None, None
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return usage.get("input_tokens"), usage.get("output_tokens")
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        token_usage = metadata.get("token_usage")
        if isinstance(token_usage, dict):
            return (
                token_usage.get("prompt_tokens"),
                token_usage.get("completion_tokens"),
            )
    return None, None


def _usage_record(
    role: str,
    config: dict | None,
    seconds: float,
    response: Any,
    model: str | None = None,
) -> UsageRecord:
    """Build one usage record for a node run.

    ``model`` overrides the role's configured model — used when a call
    ran on the escalation model instead of the role's normal model, so
    the summary table shows which model each call used.
    """
    model_str = model
    if model_str is None:
        provider, resolved_model = resolve_role_model(role, config)
        model_str = f"{provider}/{resolved_model}"
    input_tokens, output_tokens = _extract_usage(response)
    return UsageRecord(
        role=role,
        model=model_str,
        seconds=round(seconds, 3),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _emit_activity(kind: str, role: str, **payload: Any) -> None:
    """Emit a real-time custom stream event when running inside LangGraph."""
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
        if callable(writer):
            writer({"kind": kind, "role": role, **payload})
    except Exception:
        pass


def planner_node(state: ResearchState, app_config: dict | None = None) -> dict:
    """Decompose the question into sub-tasks, and route each one to a model.

    The Planner tags every sub-task with a difficulty and the capabilities
    it needs; the Router then picks the best model key from the ``models:``
    pool for each sub-task, so an easy fact lookup and a hard reasoning
    task do not end up on the same model. When the pool is missing or no
    model fits, the sub-task falls back to the researcher's role model.
    """
    started = time.perf_counter()
    p_provider, p_model = resolve_role_model("planner", app_config)
    _emit_activity(
        "agent_start",
        "planner",
        model=f"{p_provider}/{p_model}",
        detail=f"Organizing requirements: {state['question'][:80]}",
    )
    llm = get_llm_for_role("planner", app_config)
    max_subtasks = _max_subtasks(app_config)
    plan = invoke_with_fallback(
        llm,
        lambda m: m.with_structured_output(Plan).invoke(
            PLANNER_PROMPT.format(
                question=state["question"],
                count_phrase=_planner_count_phrase(max_subtasks),
            )
        ),
        fallback=_fallback_config(app_config),
        custom_providers=_custom_providers(app_config),
    )
    models = (app_config or {}).get("models")
    if not isinstance(models, dict):
        models = {}
    _, researcher_model = resolve_role_model("researcher", app_config)
    subtasks: list[SubTask] = []
    # The prompt asks for the right count, and this slice guarantees the
    # cap even if the model returns more sub-tasks than asked.
    for i, item in enumerate(plan.subtasks[:max_subtasks]):
        subtask: SubTask = {
            "id": f"T{i + 1}",
            "title": item.title,
            "query": item.query,
            "description": item.description,
            "difficulty": item.difficulty,
            "needs": list(item.needs),
            "assigned_model": "",
            "assigned_role": item.assigned_role.strip(),
        }
        subtask["assigned_model"] = route_subtask(
            subtask, models, researcher_model
        )
        subtasks.append(subtask)
        _emit_activity(
            "dispatch",
            "planner",
            to_role="researcher",
            subtask_id=subtask["id"],
            persona=subtask["assigned_role"] or "Researcher",
            model=subtask["assigned_model"] or researcher_model,
            detail=f"{subtask['id']}: {subtask['title']}",
        )
    return {
        "brief": plan.brief.strip(),
        "plan": subtasks,
        "usage": [
            _usage_record("planner", app_config, time.perf_counter() - started, plan)
        ],
    }


def researcher_node(state: ResearchState, app_config: dict | None = None) -> dict:
    """Search the web for one sub-task and summarize what was found.

    When the first search returns no results, the node retries once with
    a simpler query (the sub-task title) before giving up — the search
    source is flaky and one empty response should not starve the
    sub-task. Only the URLs actually returned are recorded as sources.

    After the first summary, the node asks the LLM whether the evidence
    was thin, contradictory, or too complex for a reliable summary. If
    so — and an escalation model is configured and this sub-task has not
    escalated before — the summary is redone by the stronger model with
    the same evidence and prompt. The escalation call goes through the
    same error fallback as every other call. When escalation is not
    configured, or the judgment says no, no extra call is made.
    """
    started = time.perf_counter()
    subtask = state["subtask"]
    subtask_id = subtask["id"]
    persona = subtask.get("assigned_role") or "Researcher"
    assigned_key = subtask.get("assigned_model") or ""
    routed = resolve_model_by_key(assigned_key, app_config) if assigned_key else None
    r_provider, r_model = routed or resolve_role_model("researcher", app_config)
    _emit_activity(
        "agent_start",
        "researcher",
        subtask_id=subtask_id,
        persona=persona,
        model=f"{r_provider}/{r_model}",
        detail=f"Searching: {subtask['query']}",
    )
    _emit_activity(
        "tool_call",
        "researcher",
        subtask_id=subtask_id,
        tool="web_search",
        detail=subtask["query"],
    )
    results = search_web(subtask["query"], max_results=_search_max_results())
    if not results:
        retry_query = _simplified_query(subtask)
        if retry_query:
            print(
                f"Search returned no results for {subtask['id']}, "
                "retrying with a simpler query..."
            )
            _emit_activity(
                "tool_call",
                "researcher",
                subtask_id=subtask_id,
                tool="web_search (retry)",
                detail=retry_query,
            )
            results = search_web(retry_query, max_results=_search_max_results())
    _emit_activity(
        "tool_result",
        "researcher",
        subtask_id=subtask_id,
        tool="web_search",
        detail=f"{len(results)} results",
    )

    evidence_parts: list[str] = []
    for result in results[: _fetch_top_n()]:
        _emit_activity(
            "tool_call",
            "researcher",
            subtask_id=subtask_id,
            tool="fetch_url",
            detail=result["url"],
        )
        try:
            page_text = fetch_url(result["url"], max_chars=_fetch_max_chars())
        except Exception:
            page_text = ""
        body = page_text or result.get("snippet", "")
        evidence_parts.append(f"Source: {result['url']}\n{body}")
    if not evidence_parts:
        evidence_parts.append("(no search results)")

    prompt = RESEARCHER_PROMPT.format(
        title=subtask["title"],
        description=subtask["description"],
        evidence="\n\n".join(evidence_parts),
    )
    # Capability-based routing: run on the model the Router assigned to
    # this sub-task when it resolves in the registry; otherwise use the
    # researcher's role model. A bad or missing key never crashes the run.
    assigned_key = subtask.get("assigned_model") or ""
    routed = resolve_model_by_key(assigned_key, app_config) if assigned_key else None
    if routed is not None:
        llm = get_llm_by_key(assigned_key, app_config)
        model_str = f"{routed[0]}/{routed[1]}"
    else:
        llm = get_llm_for_role("researcher", app_config)
        model_str = None
    summary = invoke_with_fallback(
        llm,
        lambda m: m.invoke(prompt),
        fallback=_fallback_config(app_config),
        custom_providers=_custom_providers(app_config),
    )
    summary_text = str(summary.content)
    usage = [
        _usage_record(
            "researcher",
            app_config,
            time.perf_counter() - started,
            summary,
            model=model_str,
        )
    ]

    # Proactive escalation: one judgment call, then at most one redo.
    escalation_key = f"researcher:{subtask['id']}"
    already_escalated = escalation_key in (state.get("escalations") or [])
    if not already_escalated:
        escalation_llm = get_escalation_llm(app_config)
        if escalation_llm is not None:
            judgment_started = time.perf_counter()
            judgment = invoke_with_fallback(
                llm,
                lambda m: m.with_structured_output(
                    EscalationJudgment
                ).invoke(
                    ESCALATION_PROMPT.format(
                        title=subtask["title"],
                        description=subtask["description"],
                        source_count=len(results),
                        summary=summary_text,
                    )
                ),
                fallback=_fallback_config(app_config),
                custom_providers=_custom_providers(app_config),
            )
            usage.append(
                _usage_record(
                    "researcher",
                    app_config,
                    time.perf_counter() - judgment_started,
                    judgment,
                    model=model_str,
                )
            )
            if judgment.needs_stronger_model:
                redo_started = time.perf_counter()
                redo = invoke_with_fallback(
                    escalation_llm,
                    lambda m: m.invoke(prompt),
                    fallback=_fallback_config(app_config),
                    custom_providers=_custom_providers(app_config),
                )
                usage.append(
                    _usage_record(
                        "researcher",
                        app_config,
                        time.perf_counter() - redo_started,
                        redo,
                        model=_escalation_model_str(app_config),
                    )
                )
                summary_text = str(redo.content)
                return {
                    "findings": [
                        {
                            "subtask_id": subtask["id"],
                            "subtask_title": subtask["title"],
                            "summary": summary_text,
                            "sources": [
                                result["url"]
                                for result in results
                                if result.get("url")
                            ],
                        }
                    ],
                    "usage": usage,
                    "escalations": [escalation_key],
                }

    finding: Finding = {
        "subtask_id": subtask["id"],
        "subtask_title": subtask["title"],
        "summary": summary_text,
        "sources": [result["url"] for result in results if result.get("url")],
    }
    return {"findings": [finding], "usage": usage}


def writer_node(state: ResearchState, app_config: dict | None = None) -> dict:
    """Synthesize all findings into a Markdown report.

    When the Critic asked for a stronger writer (``escalate_writer``) —
    or the Writer already escalated in an earlier round — the draft is
    written by the escalation model instead of the role's normal model.
    The first escalation records the ``"writer"`` key and clears the
    flag; later rounds keep using the escalation model without recording
    the key again. When no escalation model is configured, the role's
    normal model is used and the flag is left untouched.
    """
    started = time.perf_counter()
    w_provider, w_model = resolve_role_model("writer", app_config)
    _emit_activity(
        "agent_start",
        "writer",
        model=f"{w_provider}/{w_model}",
        detail="Synthesizing findings into Markdown report...",
    )
    findings_text = "\n\n".join(
        f"### {finding['subtask_title']}\n{finding['summary']}\n"
        f"Sources: {', '.join(finding['sources']) or 'none'}"
        for finding in state.get("findings", [])
    )
    critique_block = ""
    if state.get("critique"):
        critique_block = (
            "The Critic reviewed a previous draft and asked for these fixes. "
            f"Address them in this revision:\n{state['critique']}"
        )

    escalations = state.get("escalations") or []
    escalate_requested = bool(state.get("escalate_writer"))
    already_escalated = "writer" in escalations
    use_escalation = False
    escalation_model = None
    if escalate_requested or already_escalated:
        escalation_llm = get_escalation_llm(app_config)
        if escalation_llm is not None:
            llm = escalation_llm
            use_escalation = True
            escalation_model = _escalation_model_str(app_config)
    if not use_escalation:
        llm = get_llm_for_role("writer", app_config)

    draft = invoke_with_fallback(
        llm,
        lambda m: m.invoke(
            WRITER_PROMPT.format(
                question=state["question"],
                findings=findings_text or "(no findings yet)",
                critique_block=critique_block,
            )
        ),
        fallback=_fallback_config(app_config),
        custom_providers=_custom_providers(app_config),
    )
    update: dict = {
        "draft": str(draft.content),
        "usage": [
            _usage_record(
                "writer",
                app_config,
                time.perf_counter() - started,
                draft,
                model=escalation_model,
            )
        ],
    }
    if use_escalation and not already_escalated:
        update["escalations"] = ["writer"]
    if use_escalation and escalate_requested:
        update["escalate_writer"] = False
    return update


def critic_node(state: ResearchState, app_config: dict | None = None) -> dict:
    """Review the draft; request a revision round unless the budget is spent."""
    started = time.perf_counter()
    c_provider, c_model = resolve_role_model("critic", app_config)
    _emit_activity(
        "agent_start",
        "critic",
        model=f"{c_provider}/{c_model}",
        detail="Reviewing draft against retrieved evidence...",
    )
    llm = get_llm_for_role("critic", app_config)
    findings_text = "\n\n".join(
        f"### {finding['subtask_title']}\n{finding['summary']}"
        for finding in state.get("findings", [])
    )
    fact_check = (state.get("fact_check") or "").strip()
    fact_check_block = (
        f"\nFact-checker report:\n{fact_check}\n" if fact_check else ""
    )
    critique = invoke_with_fallback(
        llm,
        lambda m: m.with_structured_output(Critique).invoke(
            CRITIC_PROMPT.format(
                question=state["question"],
                findings=findings_text or "(no findings yet)",
                fact_check_block=fact_check_block,
                draft=state.get("draft", ""),
            )
        ),
        fallback=_fallback_config(app_config),
        custom_providers=_custom_providers(app_config),
    )

    revision_count = int(state.get("revision_count", 0))
    max_revisions = int(state.get("max_revisions", 2))
    needs_revision = bool(critique.needs_revision) and revision_count < max_revisions
    if needs_revision:
        revision_count += 1

    lines = []
    for issue in critique.issues:
        lines.append(f"- Issue: {issue}")
    for suggestion in critique.suggestions:
        lines.append(f"- Suggestion: {suggestion}")
    critique_text = "\n".join(lines) if lines else "No issues found."

    return {
        "critique": critique_text,
        "needs_revision": needs_revision,
        "revision_count": revision_count,
        # Only meaningful when a revision was actually requested; the
        # Writer consumes the flag on its next run.
        "escalate_writer": bool(critique.escalate_writer) and needs_revision,
        "usage": [
            _usage_record(
                "critic", app_config, time.perf_counter() - started, critique
            )
        ],
    }


def fact_checker_node(
    state: ResearchState, app_config: dict | None = None
) -> dict:
    """Verify claims in the draft against the retrieved findings."""
    started = time.perf_counter()
    f_provider, f_model = resolve_role_model("fact_checker", app_config)
    _emit_activity(
        "agent_start",
        "fact_checker",
        model=f"{f_provider}/{f_model}",
        detail="Auditing factual claims against sources...",
    )
    llm = get_llm_for_role("fact_checker", app_config)
    findings_text = "\n\n".join(
        f"### {finding['subtask_title']}\n{finding['summary']}"
        for finding in state.get("findings", [])
    )
    result = invoke_with_fallback(
        llm,
        lambda m: m.with_structured_output(FactCheckResult).invoke(
            FACT_CHECKER_PROMPT.format(
                findings=findings_text or "(no findings yet)",
                draft=state.get("draft", ""),
            )
        ),
        fallback=_fallback_config(app_config),
        custom_providers=_custom_providers(app_config),
    )
    lines: list[str] = []
    if result.summary:
        lines.append(f"Verdict: {result.summary}")
    for claim in result.unsupported_claims:
        lines.append(f"- Unsupported: {claim}")
    if not result.unsupported_claims and not result.summary:
        lines.append(
            f"Verified {len(result.verified_claims)} claims; no unsupported claims found."
        )
    return {
        "fact_check": "\n".join(lines),
        "usage": [
            _usage_record(
                "fact_checker", app_config, time.perf_counter() - started, result
            )
        ],
    }


def translator_node(
    state: ResearchState, app_config: dict | None = None
) -> dict:
    """Translate the approved Markdown report into ``target_language``."""
    target_language = (
        state.get("target_language")
        or (app_config or {}).get("target_language")
        or ""
    ).strip()
    if not target_language:
        return {}
    started = time.perf_counter()
    t_provider, t_model = resolve_role_model("translator", app_config)
    _emit_activity(
        "agent_start",
        "translator",
        model=f"{t_provider}/{t_model}",
        detail=f"Translating report into {target_language}...",
    )
    llm = get_llm_for_role("translator", app_config)
    translated = invoke_with_fallback(
        llm,
        lambda m: m.invoke(
            TRANSLATOR_PROMPT.format(
                target_language=target_language,
                draft=state.get("draft", ""),
            )
        ),
        fallback=_fallback_config(app_config),
        custom_providers=_custom_providers(app_config),
    )
    return {
        "draft": str(translated.content),
        "usage": [
            _usage_record(
                "translator", app_config, time.perf_counter() - started, translated
            )
        ],
    }
