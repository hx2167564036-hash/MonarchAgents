"""CourtEngine: MonarchAgents core state machine and Cabinet orchestration (M1)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from researchcrew.main import load_config

from .. import DEFAULT_REJECTION_THRESHOLD
from ..adapters import AgentResult, APIAdapter, BaseAdapter, CLIAdapter
from ..storage import DEFAULT_DB_PATH, CourtRepository
from ..tools import SkillManager, ToolRegistry
from .messages import msg


def _extract_json_block(text: str) -> dict[str, Any]:
    """Best-effort extraction of a JSON object from an LLM response."""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1)
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(stripped[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


class CourtEngine:
    """Drives the Monarch -> Cabinet -> Minister lifecycle with full audit trail."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        adapter_factory: Any | None = None,
        registry: ToolRegistry | None = None,
        skills_dir: Path | str | None = None,
        language: str | Callable[[], str] | None = None,
    ) -> None:
        self.repo = CourtRepository(db_path)
        self._adapter_factory = adapter_factory
        self._language = language
        self.registry = registry if registry is not None else ToolRegistry()
        resolved_skills = (
            Path(skills_dir) if skills_dir else Path(db_path).parent / "skills"
        )
        self.skills = SkillManager(skills_dir=resolved_skills, registry=self.registry)

    def _lang(self) -> str:
        lang = self._language() if callable(self._language) else self._language
        return str(lang or "en")

    def _t(self, key: str, **kw: Any) -> str:
        """A user-facing system string in the app's current language."""
        return msg(self._lang(), key, **kw)

    def build_adapter(self, agent: dict[str, Any]) -> BaseAdapter:
        """Instantiate a CLI or API adapter from a stored agent record."""
        if self._adapter_factory is not None:
            return self._adapter_factory(agent)
        cfg = agent.get("config") or {}
        if agent["adapter_type"] == "cli":
            return CLIAdapter(
                cli_kind=str(cfg.get("cli_kind") or "claude_code"),
                binary=cfg.get("binary"),
            )
        app_cfg = load_config("config.yaml")
        return APIAdapter(
            provider=str(cfg.get("provider") or "deepseek"),
            model=cfg.get("model"),
            temperature=float(cfg.get("temperature", 0.0)),
            custom_providers=app_cfg.get("custom_providers"),
            api_key=cfg.get("api_key") or None,
            base_url=cfg.get("base_url") or None,
        )

    def _get_cabinet_position_and_adapter(self) -> tuple[dict[str, Any], BaseAdapter]:
        positions = self.repo.list_positions(status="active")
        cabinet_pos = next(
            (p for p in positions if p.get("title_key") == "cabinet"), None
        )
        if not cabinet_pos or not cabinet_pos.get("agent_id"):
            raise RuntimeError(self._t("no_cabinet"))
        agent = self.repo.get_agent(cabinet_pos["agent_id"])
        if not agent:
            raise RuntimeError(self._t("agent_not_found", agent_id=cabinet_pos["agent_id"]))
        return cabinet_pos, self.build_adapter(agent)

    def _record_agent_cost(self, task_id: str, agent_id: str | None, res: AgentResult) -> None:
        self.repo.record_cost(
            task_id=task_id,
            agent_id=agent_id,
            model=res.model,
            seconds=res.seconds,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
        )

    # --- 1. Edict -> Cabinet Clarification & Checklist ----------------------
    def submit_edict(
        self,
        edict: str,
        *,
        rejection_threshold: int = DEFAULT_REJECTION_THRESHOLD,
        budget_limit: float | None = None,
    ) -> dict[str, Any]:
        """Accept a rough edict from the Monarch and ask Cabinet for a checklist."""
        task = self.repo.create_task(
            edict=edict,
            status="clarifying",
            rejection_threshold=rejection_threshold,
            budget_limit=budget_limit,
        )
        try:
            cabinet_pos, cabinet_adapter = self._get_cabinet_position_and_adapter()
            active_ministers = [
                p for p in self.repo.list_positions(status="active") if p["id"] != cabinet_pos["id"]
            ]
            roster_desc = (
                "\n".join(
                    f"- position_id={p['id']}, title={p['title_key']}, "
                    f"scope={p['scope']}, reports_to={p['reports_to']}"
                    for p in active_ministers
                )
                or "(no ministers appointed yet)"
            )

            prompt = (
                "You are the Cabinet coordinator. Clarify the Monarch's edict, "
                "propose sub-tasks assigned to active positions, and return JSON:\n"
                '{"summary": "...", "questions": ["..."], "items": ['
                '{"id": "S1", "title": "...", "position_id": "...", '
                '"standard": "...", "reports_to": "cabinet"}'
                "]}\n\n"
                f"Edict: {edict}\n\nActive positions:\n{roster_desc}"
            )
            res = cabinet_adapter.dispatch(prompt)
            self._record_agent_cost(task["id"], cabinet_pos["agent_id"], res)

            parsed = _extract_json_block(res.content)
            items = parsed.get("items")
            if not isinstance(items, list) or not items:
                fallback_pos = active_ministers[0]["id"] if active_ministers else cabinet_pos["id"]
                items = [
                    {
                        "id": "S1",
                        "title": edict,
                        "position_id": fallback_pos,
                        "standard": self._t("fallback_standard"),
                        "reports_to": "cabinet",
                    }
                ]

            checklist = self.repo.save_checklist(task["id"], items)
            self.repo.log_message(
                task["id"],
                from_role="cabinet",
                to_role="monarch",
                channel="cabinet",
                content=(
                    parsed.get("summary")
                    or self._t("prepared_checklist", n=len(items))
                ),
            )
            updated = self.repo.update_task(task["id"], status="awaiting_confirmation")
            return {
                "task": updated,
                "checklist": checklist,
                "questions": parsed.get("questions") or [],
            }
        except Exception:
            # The edict was never accepted (e.g. the cabinet agent has no
            # API key configured): remove the placeholder row so a failed
            # submit does not leave a ghost task stuck in "clarifying".
            self.repo.delete_task(task["id"])
            raise

    # --- 2. Confirm Checklist -> Dispatch -> Execute -> Cabinet Acceptance --
    def confirm_and_dispatch(
        self,
        task_id: str,
        confirmed_items: list[dict[str, Any]] | None = None,
        user_notes: str = "",
    ) -> dict[str, Any]:
        """Confirm the checklist (mandatory gate) and run all sub-tasks."""
        task = self.repo.get_task(task_id)
        if not task:
            raise ValueError(self._t("task_not_found", task_id=task_id))
        if task["status"] == "voided":
            raise ValueError(self._t("task_voided_error", task_id=task_id))
        chk = self.repo.get_checklist(task_id)
        if not chk:
            raise ValueError(self._t("no_checklist", task_id=task_id))

        chk = self.repo.confirm_checklist(task_id, items=confirmed_items, user_notes=user_notes)
        assert chk is not None
        self.repo.update_task(task_id, status="dispatched")
        self.repo.log_message(
            task_id,
            from_role="monarch",
            to_role="cabinet",
            channel="cabinet",
            content=(
                self._t("checklist_confirmed", n=len(chk["items"])) + f" {user_notes}"
            ).strip(),
        )

        self.repo.update_task(task_id, status="in_progress")
        subtask_results = []
        for item in chk["items"]:
            subtask = self.repo.create_task(
                edict=str(item.get("title") or task["edict"]),
                parent_id=task_id,
                position_id=item.get("position_id"),
                status="dispatched",
                rejection_threshold=task["rejection_threshold"],
                budget_limit=task["budget_limit"],
            )
            self.repo.log_message(
                task_id,
                from_role="cabinet",
                to_role=str(item.get("position_id") or "minister"),
                channel="cabinet",
                content=self._t(
                    "dispatched",
                    task_id=subtask["id"],
                    title=subtask["edict"],
                    standard=item.get("standard", ""),
                ),
            )
            sub_res = self._execute_and_accept_subtask(
                parent_task_id=task_id,
                subtask=subtask,
                standard=str(item.get("standard") or ""),
            )
            subtask_results.append(sub_res)

        statuses = {s["status"] for s in subtask_results}
        if "escalation_needed" in statuses:
            final_status = "escalation_needed"
        elif statuses == {"presented"}:
            final_status = "presented"
        else:
            final_status = "in_progress"
        final_task = self.repo.update_task(task_id, status=final_status)
        return {"task": final_task, "subtasks": subtask_results}

    def _build_dispatch_context(
        self, parent_task_id: str, subtask: dict[str, Any]
    ) -> str:
        """Assemble the authoritative context injected into a minister's
        dispatch prompt, entirely from data already on record:

        - the Monarch's original edict for the parent task — the definition
          of what the subject IS, which the minister must trust over any
          outside assumption (e.g. a same-named product found on the web);
        - the confirmed checklist — the whole plan, so the minister sees
          where its own assignment ends and other positions' work begins;
        - the Monarch's notes recorded when the checklist was confirmed.

        Returns "" when the parent task is unavailable, in which case the
        dispatch prompt keeps its previous bare form.
        """
        parent = self.repo.get_task(parent_task_id)
        if not parent:
            return ""
        lines = [
            "Authoritative context from the Cabinet — the Monarch's edict "
            "and the confirmed plan below define the subject of this work. "
            "Follow them over any outside assumption (for example a "
            "same-named product, project or term found elsewhere):",
            f"Overall edict: {parent['edict']}",
        ]
        chk = self.repo.get_checklist(parent_task_id)
        if chk and chk["items"]:
            lines.append("Confirmed plan:")
            for item in chk["items"]:
                marker = ""
                if (
                    str(item.get("title") or "") == subtask["edict"]
                    and item.get("position_id") == subtask.get("position_id")
                ):
                    marker = " <- your assignment"
                lines.append(
                    f"- {item.get('title', '')} "
                    f"(assigned to position {item.get('position_id', '')}){marker}"
                )
            notes = str(chk.get("user_notes") or "").strip()
            if notes:
                lines.append(f"Monarch's confirmation notes: {notes}")
        return "\n".join(lines)

    def _execute_and_accept_subtask(
        self,
        *,
        parent_task_id: str,
        subtask: dict[str, Any],
        standard: str,
    ) -> dict[str, Any]:
        pos_id = subtask.get("position_id")
        pos = self.repo.get_position(pos_id) if pos_id else None
        if not pos or pos["status"] != "active" or not pos.get("agent_id"):
            raise RuntimeError(f"Position {pos_id!r} is not active or has no agent.")
        agent = self.repo.get_agent(pos["agent_id"])
        if not agent:
            raise RuntimeError(f"Agent {pos['agent_id']!r} not found.")
        minister_adapter = self.build_adapter(agent)
        cabinet_pos, cabinet_adapter = self._get_cabinet_position_and_adapter()

        rejection_count = int(subtask["rejection_count"])
        threshold = int(subtask["rejection_threshold"])
        last_reason = ""
        context_block = self._build_dispatch_context(parent_task_id, subtask)
        context_section = f"\n{context_block}\n\n" if context_block else ""

        while True:
            self.repo.update_task(subtask["id"], status="in_progress")
            rework_note = (
                f"\nPrevious rejection reason to fix: {last_reason}"
                if last_reason
                else ""
            )
            minister_prompt = (
                f"Position scope: {pos['scope']}\n"
                f"Reports to: {pos['reports_to']}\n"
                f"{context_section}"
                f"Task: {subtask['edict']}\n"
                f"Acceptance standard: {standard}{rework_note}"
            )
            if isinstance(minister_adapter, APIAdapter):
                allowed = pos.get("tools") or None
                m_res = minister_adapter.dispatch(
                    minister_prompt,
                    tools=self.registry,
                    allowed_tools=allowed,
                    on_tool_call=lambda tname, targs, tout: self.repo.log_message(
                        parent_task_id,
                        from_role=pos["id"],
                        to_role="tools",
                        channel="direct",
                        content=f"Called {tname}({targs}) -> {tout[:200]}",
                    ),
                )
            else:
                m_res = minister_adapter.dispatch(minister_prompt)
            self._record_agent_cost(parent_task_id, agent["id"], m_res)
            self.repo.record_memorial(
                subtask["id"], pos["id"], m_res.content, verdict="pending"
            )
            self.repo.update_task(subtask["id"], status="awaiting_acceptance")

            review_prompt = (
                "You are the Cabinet accepting a deliverable. Respond with JSON:\n"
                '{"approved": true/false, "reason": "mandatory explanation"}\n\n'
                f"Task: {subtask['edict']}\nStandard: {standard}\nDeliverable:\n{m_res.content}"
            )
            c_res = cabinet_adapter.dispatch(review_prompt)
            self._record_agent_cost(parent_task_id, cabinet_pos["agent_id"], c_res)
            review = _extract_json_block(c_res.content)
            approved = bool(review.get("approved", True))
            reason = str(
                review.get("reason")
                or (self._t("review_ok_default") if approved else self._t("review_bad_default"))
            )

            if approved:
                self.repo.record_memorial(
                    subtask["id"], pos["id"], m_res.content, verdict="approved", reason=reason
                )
                self.repo.log_message(
                    parent_task_id,
                    from_role="cabinet",
                    to_role="monarch",
                    channel="cabinet",
                    content=self._t("accepted", task_id=subtask["id"], reason=reason),
                )
                return self.repo.update_task(subtask["id"], status="presented")  # type: ignore[return-value]

            rejection_count += 1
            last_reason = reason
            self.repo.record_memorial(
                subtask["id"], pos["id"], m_res.content, verdict="rejected", reason=reason
            )
            self.repo.log_message(
                parent_task_id,
                from_role="cabinet",
                to_role=pos["id"],
                channel="cabinet",
                content=self._t(
                    "rejected", task_id=subtask["id"], count=rejection_count, reason=reason
                ),
            )
            if rejection_count >= threshold:
                self.repo.log_message(
                    parent_task_id,
                    from_role="cabinet",
                    to_role="monarch",
                    channel="cabinet",
                    content=self._t(
                        "threshold_reached", task_id=subtask["id"], threshold=threshold
                    ),
                )
                return self.repo.update_task(  # type: ignore[return-value]
                    subtask["id"], status="escalation_needed", rejection_count=rejection_count
                )
            self.repo.update_task(
                subtask["id"], status="rejected", rejection_count=rejection_count
            )

    def void_task(self, task_id: str) -> dict[str, Any]:
        """Void a task at the Monarch's command: it leaves the active lists
        and never runs again. Subtasks are voided with it; a presented task
        is a completed record and cannot be voided."""
        task = self.repo.get_task(task_id)
        if not task:
            raise ValueError(self._t("task_not_found", task_id=task_id))
        if task["status"] == "presented":
            raise ValueError(self._t("already_presented"))
        if task["status"] == "voided":
            return task
        for sub in self.repo.list_tasks(parent_id=task_id):
            if sub["status"] != "presented":
                self.repo.update_task(sub["id"], status="voided")
        updated = self.repo.update_task(task_id, status="voided")
        self.repo.log_message(
            task_id,
            from_role="monarch",
            to_role="cabinet",
            channel="cabinet",
            content=self._t("voided_log"),
        )
        return updated  # type: ignore[return-value]

    # --- 3. Monarch Escalation Resolution & Dismissal Reassignment ----------
    def resolve_escalation(
        self, task_id: str, decision: str, notes: str = ""
    ) -> dict[str, Any]:
        """Handle Monarch's decision when rejection threshold is reached."""
        if decision not in ("continue", "adjust_plan", "accept_as_is"):
            raise ValueError(self._t("invalid_decision", decision=decision))
        task = self.repo.get_task(task_id)
        if not task:
            raise ValueError(self._t("task_not_found", task_id=task_id))

        self.repo.log_message(
            task_id,
            from_role="monarch",
            to_role="cabinet",
            channel="cabinet",
            content=(
                self._t("escalation_decision", decision=decision) + f" {notes}"
            ).strip(),
        )
        if decision == "accept_as_is":
            for sub in self.repo.list_tasks(parent_id=task_id):
                if sub["status"] == "escalation_needed":
                    self.repo.update_task(sub["id"], status="presented")
            return self.repo.update_task(task_id, status="presented")  # type: ignore[return-value]

        if decision == "adjust_plan":
            return self.repo.update_task(task_id, status="clarifying")  # type: ignore[return-value]

        # decision == "continue": reset rejection count on escalated subtasks and retry
        chk = self.repo.get_checklist(task_id)
        standards = {
            str(it.get("title")): str(it.get("standard") or "")
            for it in (chk["items"] if chk else [])
        }
        for sub in self.repo.list_tasks(parent_id=task_id):
            if sub["status"] == "escalation_needed":
                reset_sub = self.repo.update_task(sub["id"], status="dispatched", rejection_count=0)
                assert reset_sub is not None
                self._execute_and_accept_subtask(
                    parent_task_id=task_id,
                    subtask=reset_sub,
                    standard=standards.get(sub["edict"], ""),
                )
        subs = self.repo.list_tasks(parent_id=task_id)
        final_status = (
            "presented"
            if all(s["status"] == "presented" for s in subs)
            else "escalation_needed"
        )
        return self.repo.update_task(task_id, status=final_status)  # type: ignore[return-value]

    def dismiss_and_reassign(
        self,
        position_id: str,
        reason: str,
        new_position_id: str | None = None,
    ) -> dict[str, Any]:
        """Dismiss a position and reassign any unfinished tasks to another active position."""
        dismissed, unfinished = self.repo.dismiss_position(position_id, reason=reason)
        if not dismissed:
            raise ValueError(f"Position {position_id!r} not found.")

        reassigned: list[dict[str, Any]] = []
        if unfinished:
            target_id = new_position_id
            if not target_id:
                active = self.repo.list_positions(status="active")
                candidate = next((p for p in active if p["title_key"] != "cabinet"), None)
                if not candidate and active:
                    candidate = active[0]
                target_id = candidate["id"] if candidate else None
            if not target_id:
                raise RuntimeError(self._t("no_position_for_reassign"))
            for task in unfinished:
                updated = self.repo.update_task(task["id"], position_id=target_id)
                if updated:
                    reassigned.append(updated)
                parent_id = task.get("parent_id") or task["id"]
                self.repo.log_message(
                    parent_id,
                    from_role="cabinet",
                    to_role=target_id,
                    channel="cabinet",
                    content=self._t(
                        "reassigned",
                        task_id=task["id"],
                        position_id=position_id,
                        reason=reason,
                    ),
                )
        return {"position": dismissed, "reassigned": reassigned}
