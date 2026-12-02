"""Repository / DAO functions for MonarchAgents SQLite persistence."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import DEFAULT_REJECTION_THRESHOLD
from .db import DEFAULT_DB_PATH, get_connection, init_db


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class CourtRepository:
    """Thin, explicit SQLite repository for all 7 MonarchAgents tables."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = init_db(db_path)

    # --- Agents -------------------------------------------------------------
    def register_agent(
        self,
        name: str,
        adapter_type: str,
        config: dict[str, Any] | None = None,
        notes: str = "",
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        aid = agent_id or _new_id("agt")
        now = _now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO agents
                   (id, name, adapter_type, config_json, status, notes, created_at)
                   VALUES (?, ?, ?, ?, 'active', ?, ?)""",
                (aid, name, adapter_type, json.dumps(config or {}), notes, now),
            )
            conn.commit()
        return self.get_agent(aid)  # type: ignore[return-value]

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json") or "{}")
        return d

    def list_agents(self) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM agents ORDER BY created_at DESC").fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json") or "{}")
            out.append(d)
        return out

    # --- Positions & Appointments -------------------------------------------
    def appoint_position(
        self,
        title_key: str,
        scope: str,
        reports_to: str = "cabinet",
        agent_id: str | None = None,
        tools: list[str] | None = None,
        budget_limit: float | None = None,
        reason: str = "Appointed by monarch",
        position_id: str | None = None,
    ) -> dict[str, Any]:
        pid = position_id or _new_id("pos")
        now = _now_iso()
        history = [
            {"action": "appoint", "agent_id": agent_id, "reason": reason, "at": now}
        ]
        with get_connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO positions
                   (id, title_key, scope, reports_to, agent_id, tools_json,
                    budget_limit, status, history_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)""",
                (
                    pid,
                    title_key,
                    scope,
                    reports_to,
                    agent_id,
                    json.dumps(tools or []),
                    budget_limit,
                    json.dumps(history, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()
        return self.get_position(pid)  # type: ignore[return-value]

    def get_position(self, position_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM positions WHERE id = ?", (position_id,)
            ).fetchone()
        if not row:
            return None
        return self._decode_position(dict(row))

    def list_positions(self, status: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM positions WHERE status = ? ORDER BY created_at ASC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM positions ORDER BY created_at ASC"
                ).fetchall()
        return [self._decode_position(dict(r)) for r in rows]

    def dismiss_position(
        self, position_id: str, reason: str = "Dismissed by monarch"
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Dismiss a position and return ``(updated_position, unfinished_tasks)``."""
        pos = self.get_position(position_id)
        if not pos:
            return None, []
        now = _now_iso()
        history = list(pos["history"])
        history.append(
            {
                "action": "dismiss",
                "agent_id": pos.get("agent_id"),
                "reason": reason,
                "at": now,
            }
        )
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE positions SET status = 'dismissed', history_json = ? WHERE id = ?",
                (json.dumps(history, ensure_ascii=False), position_id),
            )
            unfinished_rows = conn.execute(
                """SELECT * FROM tasks
                   WHERE position_id = ? AND status NOT IN ('presented', 'escalation_needed')""",
                (position_id,),
            ).fetchall()
            conn.commit()
        return self.get_position(position_id), [dict(r) for r in unfinished_rows]

    @staticmethod
    def _decode_position(d: dict[str, Any]) -> dict[str, Any]:
        d["tools"] = json.loads(d.pop("tools_json") or "[]")
        d["history"] = json.loads(d.pop("history_json") or "[]")
        return d

    # --- Tasks --------------------------------------------------------------
    def create_task(
        self,
        edict: str,
        *,
        parent_id: str | None = None,
        position_id: str | None = None,
        status: str = "drafted",
        rejection_threshold: int = DEFAULT_REJECTION_THRESHOLD,
        budget_limit: float | None = None,
    ) -> dict[str, Any]:
        tid = _new_id("tsk")
        now = _now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO tasks
                   (id, parent_id, edict, status, position_id, rejection_count,
                    rejection_threshold, budget_limit, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?)""",
                (
                    tid,
                    parent_id,
                    edict,
                    status,
                    position_id,
                    rejection_threshold,
                    budget_limit,
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_task(tid)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return dict(row) if row else None

    def list_tasks(self, parent_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            if parent_id is None:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE parent_id IS NULL ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE parent_id = ? ORDER BY created_at ASC",
                    (parent_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def update_task(
        self,
        task_id: str,
        *,
        status: str | None = None,
        position_id: str | None = None,
        rejection_count: int | None = None,
    ) -> dict[str, Any] | None:
        fields: list[str] = ["updated_at = ?"]
        params: list[Any] = [_now_iso()]
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if position_id is not None:
            fields.append("position_id = ?")
            params.append(position_id)
        if rejection_count is not None:
            fields.append("rejection_count = ?")
            params.append(rejection_count)
        params.append(task_id)
        with get_connection(self.db_path) as conn:
            conn.execute(f"UPDATE tasks SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
        return self.get_task(task_id)

    def delete_task(self, task_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            conn.commit()

    def delete_agent(self, agent_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM agents WHERE id = ?", (agent_id,))
            conn.commit()

    # --- Checklists ---------------------------------------------------------
    def save_checklist(self, task_id: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        cid = _new_id("chk")
        now = _now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO checklists
                   (id, task_id, items_json, confirmed, user_notes, created_at)
                   VALUES (?, ?, ?, 0, '', ?)""",
                (cid, task_id, json.dumps(items, ensure_ascii=False), now),
            )
            conn.commit()
        return self.get_checklist(task_id)  # type: ignore[return-value]

    def get_checklist(self, task_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM checklists WHERE task_id = ? ORDER BY created_at DESC LIMIT 1",
                (task_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["items"] = json.loads(d.pop("items_json") or "[]")
        d["confirmed"] = bool(d["confirmed"])
        return d

    def confirm_checklist(
        self,
        task_id: str,
        items: list[dict[str, Any]] | None = None,
        user_notes: str = "",
    ) -> dict[str, Any] | None:
        chk = self.get_checklist(task_id)
        if not chk:
            return None
        updated_items = items if items is not None else chk["items"]
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE checklists SET confirmed = 1, items_json = ?, user_notes = ? WHERE id = ?",
                (json.dumps(updated_items, ensure_ascii=False), user_notes, chk["id"]),
            )
            conn.commit()
        return self.get_checklist(task_id)

    # --- Memorials / Messages / Costs ---------------------------------------
    def record_memorial(
        self,
        task_id: str,
        position_id: str | None,
        content: str,
        verdict: str = "pending",
        reason: str = "",
    ) -> dict[str, Any]:
        mid = _new_id("mem")
        now = _now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO memorials
                   (id, task_id, position_id, content, verdict, reason, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (mid, task_id, position_id, content, verdict, reason, now),
            )
            conn.commit()
        return {
            "id": mid,
            "task_id": task_id,
            "position_id": position_id,
            "content": content,
            "verdict": verdict,
            "reason": reason,
            "created_at": now,
        }

    def list_memorials(self, task_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM memorials WHERE task_id = ? ORDER BY created_at ASC",
                (task_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def log_message(
        self,
        task_id: str,
        from_role: str,
        to_role: str,
        content: str,
        channel: str = "cabinet",
    ) -> dict[str, Any]:
        mid = _new_id("msg")
        now = _now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO messages
                   (id, task_id, from_role, to_role, channel, content, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (mid, task_id, from_role, to_role, channel, content, now),
            )
            conn.commit()
        return {
            "id": mid,
            "task_id": task_id,
            "from_role": from_role,
            "to_role": to_role,
            "channel": channel,
            "content": content,
            "created_at": now,
        }

    def list_messages(self, task_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE task_id = ? ORDER BY created_at ASC",
                (task_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_cost(
        self,
        task_id: str,
        agent_id: str | None,
        model: str,
        seconds: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO costs
                   (task_id, agent_id, model, seconds, input_tokens, output_tokens, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    task_id,
                    agent_id,
                    model,
                    round(seconds, 3),
                    input_tokens,
                    output_tokens,
                    _now_iso(),
                ),
            )
            conn.commit()

    def list_costs(self, task_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM costs WHERE task_id = ? ORDER BY id ASC", (task_id,)
            ).fetchall()
        return [dict(r) for r in rows]
