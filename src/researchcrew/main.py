"""CLI entry point.

Usage::

    python -m researchcrew.main "What is the state of multi-agent systems?"
    python -m researchcrew.main "question" --config config.yaml -o report.md
    python -m researchcrew.main "question" --mode eco
    python -m researchcrew.main --resume <run-id>

Install the project first (``pip install -e .`` from the repo root) or run
with ``PYTHONPATH=src``. API keys come from ``.env`` (see ``.env.example``).

Every run gets a run-id and its checkpoints are stored in ``runs/`` as
``runs/<run-id>.sqlite``. Interrupt a run with Ctrl+C and resume it later
with ``--resume <run-id>`` — the graph picks up from the last checkpoint,
keeping all prior state (plan, findings, draft). At the end of a run a
cost/time summary is printed to stderr (the report itself stays on stdout,
or in the ``-o`` file).
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

from .graph import build_graph
from .modes import DEFAULT_MODE, MODE_NAMES, get_mode, resolve_model_overrides

ROLE_ORDER = [
    "planner",
    "researcher",
    "writer",
    "fact_checker",
    "critic",
    "translator",
]


def load_config(path: str | None) -> dict:
    """Load a YAML config file; return {} when it is missing or empty."""
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        print(f"warning: config file not found: {path}", file=sys.stderr)
        return {}
    import yaml

    with config_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _apply_config_to_env(config: dict) -> None:
    """Let config values act as defaults for the LLM factory and tools."""
    if config.get("provider"):
        os.environ.setdefault("LLM_PROVIDER", str(config["provider"]))
    if config.get("model"):
        os.environ.setdefault("LLM_MODEL", str(config["model"]))
    if config.get("temperature") is not None:
        os.environ.setdefault("LLM_TEMPERATURE", str(config["temperature"]))
    search = config.get("search") or {}
    if search.get("max_results") is not None:
        os.environ.setdefault("SEARCH_MAX_RESULTS", str(search["max_results"]))
    if search.get("fetch_top_n") is not None:
        os.environ.setdefault("SEARCH_FETCH_TOP_N", str(search["fetch_top_n"]))
    if search.get("fetch_max_chars") is not None:
        os.environ.setdefault("SEARCH_FETCH_MAX_CHARS", str(search["fetch_max_chars"]))


def apply_mode(config: dict, mode_name: str) -> dict:
    """Apply a run-mode preset to a loaded config dict (mutates, returns mode).

    The mode is the single knob for the run's token budget: it sets
    ``max_revisions`` and ``max_subtasks``, writes the search settings to
    the environment (direct assignment, so the mode wins over both the
    config file and the shell), merges per-role model overrides into
    ``agents:``, and drops the ``escalation:`` / ``models:`` sections
    when the mode disables them (dropping ``models:`` turns off
    capability-based routing, since the Router then has no pool).
    Returns the mode preset dict.
    """
    mode = get_mode(mode_name)
    config["max_revisions"] = mode["max_revisions"]
    config["max_subtasks"] = mode["max_subtasks"]
    os.environ["SEARCH_MAX_RESULTS"] = str(mode["search_max_results"])
    os.environ["SEARCH_FETCH_TOP_N"] = str(mode["search_fetch_top_n"])
    os.environ["SEARCH_FETCH_MAX_CHARS"] = str(mode["search_fetch_max_chars"])
    overrides = resolve_model_overrides(
        mode["model_policy"], config.get("models"), config.get("agents")
    )
    if overrides:
        agents = config.setdefault("agents", {})
        if isinstance(agents, dict):
            for role, override in overrides.items():
                agents[role] = override
    if not mode["escalation"]:
        config.pop("escalation", None)
    if not mode["routing"]:
        config.pop("models", None)
    return mode


def _print_summary(records: list[dict], mode_name: str | None = None) -> None:
    """Print the per-role cost/time summary table to stderr.

    One row per (role, model) pair: model used, number of calls,
    wall-clock seconds, and tokens as reported by the provider (``n/a``
    when the provider did not report usage). A role that escalated to a
    stronger model gets a second row for that model, so escalation is
    visible in the table. Plain text, no new dependencies. The mode
    name is printed first so a run's summary says which preset it used.
    """
    if mode_name:
        print(f"Mode: {mode_name}", file=sys.stderr)
    if not records:
        return
    by_role_model: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        by_role_model.setdefault((record["role"], record["model"]), []).append(
            record
        )

    # Roles in pipeline order; models within a role in first-seen order
    # (sorted() is stable, so the insertion order survives).
    ordered_keys = sorted(
        by_role_model,
        key=lambda k: (
            ROLE_ORDER.index(k[0]) if k[0] in ROLE_ORDER else len(ROLE_ORDER)
        ),
    )

    print(
        "\nRun summary (time = wall-clock per agent; "
        "tokens = as reported by the provider):",
        file=sys.stderr,
    )
    print(f"{'role':<11}{'model':<26}{'calls':>6}{'time':>9}{'tokens':>10}", file=sys.stderr)
    total_seconds = 0.0
    total_tokens = 0
    any_tokens = False
    for role, model in ordered_keys:
        role_records = by_role_model[(role, model)]
        seconds = sum(r["seconds"] for r in role_records)
        known_tokens = [
            (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)
            for r in role_records
            if r.get("input_tokens") is not None or r.get("output_tokens") is not None
        ]
        tokens = f"{sum(known_tokens):,}" if known_tokens else "n/a"
        total_seconds += seconds
        if known_tokens:
            total_tokens += sum(known_tokens)
            any_tokens = True
        print(
            f"{role:<11}{model:<26}{len(role_records):>6}{seconds:>8.1f}s{tokens:>10}",
            file=sys.stderr,
        )
    total_tokens_text = f"{total_tokens:,}" if any_tokens else "n/a"
    print(
        f"{'total':<11}{'':<26}{'':>6}{total_seconds:>8.1f}s{total_tokens_text:>10}",
        file=sys.stderr,
    )


def _run_with_progress(
    graph,
    initial_state: dict | None,
    run_config: dict,
    input_state: dict | None,
    resuming: bool = False,
) -> dict:
    """Run the graph, printing one progress line per stage.

    Uses ``stream_mode="updates"`` so each node's completion is visible as
    it happens. The returned dict is the merged final state (the same shape
    ``graph.invoke`` would return), so the report handling below is unchanged.
    When resuming, ``initial_state`` is the checkpointed state so far and
    ``input_state`` is ``None`` (the graph continues from the checkpoint).
    """
    state: dict = dict(initial_state) if initial_state else {}
    state.setdefault("findings", [])
    state.setdefault("usage", [])
    planned = len(state.get("plan", []) or [])
    researched = len(state.get("findings", []) or [])
    announced_writing = False

    if resuming:
        print("Resuming from checkpoint...")
    else:
        print("Planning...")
    for update in graph.stream(
        input_state, config=run_config, stream_mode="updates"
    ):
        for node, node_update in update.items():
            if "usage" in node_update:
                state["usage"] = state["usage"] + list(node_update["usage"])
            if node_update.get("escalations"):
                print(
                    "Escalated to a stronger model: "
                    + ", ".join(node_update["escalations"])
                )
            if node == "planner":
                plan = node_update.get("plan", []) or []
                state["plan"] = plan
                planned = len(plan)
                if planned:
                    print(f"Researching {planned} sub-tasks...")
                    routing = ", ".join(
                        f"{t.get('id')}->{t.get('assigned_model') or 'default'}"
                        f" ({t.get('difficulty') or 'medium'})"
                        for t in plan
                    )
                    if routing:
                        print(f"  Routed: {routing}")
                else:
                    print("No sub-tasks planned; writing draft...")
            elif node == "researcher":
                findings = node_update.get("findings", []) or []
                state["findings"] = state["findings"] + list(findings)
                researched += 1
                if planned and researched >= planned and not announced_writing:
                    print("Writing draft...")
                    announced_writing = True
            elif node == "writer":
                state["draft"] = node_update.get("draft", state.get("draft", ""))
                if not announced_writing:
                    print("Writing draft...")
                    announced_writing = True
            elif node == "fact_checker":
                state["fact_check"] = node_update.get("fact_check", "")
                print("Fact-checking draft...")
            elif node == "critic":
                state["critique"] = node_update.get("critique", "")
                state["needs_revision"] = node_update.get("needs_revision", False)
                state["revision_count"] = node_update.get(
                    "revision_count", state.get("revision_count", 0)
                )
                if state["needs_revision"]:
                    round_no = state["revision_count"]
                    print(f"Critique: revision requested (round {round_no}).")
                    print(f"Revising (round {round_no})...")
                    print("Writing draft...")
                    announced_writing = True
                else:
                    print("Critique: approved, no further revision needed.")
            elif node == "translator":
                state["draft"] = node_update.get("draft", state.get("draft", ""))
                print("Translating final report...")
    print("Done.")
    return state


def main(argv: list[str] | None = None) -> int:
    """Run the research graph for one question and print/save the report."""
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="researchcrew",
        description="Multi-agent research assistant: ask a question, get a sourced report.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="The research question to answer (not needed with --resume)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to a YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Write the Markdown report to this file instead of stdout",
    )
    parser.add_argument(
        "--provider",
        default=None,
        choices=["deepseek", "openai", "ollama"],
        help="LLM provider (overrides config and LLM_PROVIDER)",
    )
    parser.add_argument(
        "--mode",
        default=DEFAULT_MODE,
        choices=MODE_NAMES,
        help="Token-budget preset: eco (cheapest), balanced (default), "
        "quality (strongest). Adjusts models, sub-tasks, search depth, "
        "revisions, escalation and routing for the whole run.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        metavar="RUN-ID",
        help="Resume a previous run from runs/<RUN-ID>.sqlite",
    )
    parser.add_argument(
        "--fact-check",
        action="store_true",
        help="Enable the Fact-checker agent between Writer and Critic",
    )
    parser.add_argument(
        "--lang",
        default=None,
        metavar="LANG",
        help="Translate the approved report into LANG (e.g. Chinese, Japanese)",
    )
    args = parser.parse_args(argv)

    if args.resume and args.question:
        print("note: --resume ignores the question argument", file=sys.stderr)
    if not args.resume and not args.question:
        parser.error("a research question is required unless --resume is given")

    config = load_config(args.config)
    mode = apply_mode(config, args.mode)
    _apply_config_to_env(config)
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.fact_check:
        config["fact_check"] = True
    if args.lang:
        config["target_language"] = args.lang
    max_revisions = int(config.get("max_revisions", 2))
    print(f"Mode: {args.mode} ({mode['chinese_name']})")

    runs_dir = Path(__file__).resolve().parents[2] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.resume or uuid.uuid4().hex[:12]
    db_path = runs_dir / f"{run_id}.sqlite"
    if args.resume and not db_path.exists():
        print(
            f"error: no checkpoint found for run {run_id!r} ({db_path})",
            file=sys.stderr,
        )
        return 1

    run_config = {"configurable": {"thread_id": run_id}}
    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_graph(config=config, checkpointer=checkpointer)
        if args.resume:
            snapshot = graph.get_state(run_config)
            prior = dict(snapshot.values) if snapshot.values else {}
            if not prior:
                print(
                    f"error: checkpoint for run {run_id!r} is empty",
                    file=sys.stderr,
                )
                return 1
            print(
                f"Resuming run {run_id} — question: {prior.get('question', '')}"
            )
            result = _run_with_progress(
                graph, prior, run_config, input_state=None, resuming=True
            )
        else:
            initial_state = {
                "question": args.question,
                "plan": [],
                "findings": [],
                "draft": "",
                "critique": "",
                "needs_revision": False,
                "revision_count": 0,
                "max_revisions": max_revisions,
                "usage": [],
                "escalations": [],
                "escalate_writer": False,
            }
            print(f"Run ID: {run_id} (resume later with --resume {run_id})")
            result = _run_with_progress(
                graph,
                initial_state,
                run_config,
                input_state=initial_state,
                resuming=False,
            )
        # The checkpointer holds the authoritative final state (including
        # usage records from before a resume).
        final_state = graph.get_state(run_config).values
        if final_state:
            result = dict(final_state)

    report = result.get("draft", "")
    if args.output:
        output_path = Path(args.output)
        output_path.write_text(report, encoding="utf-8")
        print(f"Report written to {output_path}")
    else:
        print(report)
    _print_summary(result.get("usage", []), mode_name=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
