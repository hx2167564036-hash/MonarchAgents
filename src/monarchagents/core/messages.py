"""User-facing system messages, localized by the app's language setting.

The UI chrome is translated in the frontend locale files, but messages the
BACKEND writes into the task log (checklist confirmed, dispatched,
accepted, ...) and API error details were English-only, so a Chinese UI
showed English system text. This catalog covers those strings in Chinese
and English; other UI languages fall back to English here (the cabinet
model's own summaries follow the user's language on their own).
"""

from __future__ import annotations

_CATALOG: dict[str, dict[str, str]] = {
    "en": {
        "prepared_checklist": "Prepared {n} checklist item(s) for confirmation.",
        "fallback_standard": "Deliver a complete, verifiable result addressing the edict.",
        "checklist_confirmed": "Checklist confirmed ({n} items).",
        "dispatched": "Dispatched {task_id}: {title} (standard: {standard})",
        "accepted": "Accepted {task_id}: {reason}",
        "rejected": "Rejected {task_id} (#{count}): {reason}",
        "threshold_reached": (
            "{task_id} reached rejection threshold ({threshold}). "
            "Awaiting Monarch decision: continue / adjust_plan / accept_as_is."
        ),
        "escalation_decision": "Escalation decision: {decision}.",
        "reassigned": "Reassigned {task_id} from dismissed {position_id}: {reason}",
        "review_ok_default": "Meets standard.",
        "review_bad_default": "Needs revision.",
        "task_not_found": "Task {task_id} not found.",
        "no_checklist": "Task {task_id} has no checklist to confirm.",
        "invalid_decision": "Invalid escalation decision: {decision}",
        "no_position_for_reassign": "No active position available to reassign unfinished tasks.",
        "voided_log": "Task voided by the Monarch.",
        "task_voided_error": "Task {task_id} has been voided.",
        "already_presented": "A presented task is a completed record and cannot be voided.",
        "no_cabinet": "No active cabinet position with an assigned agent.",
        "agent_not_found": "Agent {agent_id} not found.",
        "sweep_interrupted": (
            "This task was interrupted when the app closed. "
            "Please decide: continue, adjust the plan, or accept as-is."
        ),
        "test_cli_not_found": (
            "{kind} CLI not found on this machine. Install it first, "
            "or use an API agent instead."
        ),
        "test_connected_api": "Connected — the model replied in {seconds}s.",
        "test_connected_cli": "Connected — {kind} replied in {seconds}s.",
        "agent_appointed": (
            "This agent still holds an active position. "
            "Dismiss it on the Appointments page first."
        ),
    },
    "zh": {
        "prepared_checklist": "已备好 {n} 项清单，请确认。",
        "fallback_standard": "交付完整、可核验的结果，正面回应旨意要求。",
        "checklist_confirmed": "清单已确认（{n} 项）。",
        "dispatched": "已派发 {task_id}：{title}（标准：{standard}）",
        "accepted": "已验收 {task_id}：{reason}",
        "rejected": "已打回 {task_id}（第 {count} 次）：{reason}",
        "threshold_reached": (
            "{task_id} 已达打回上限（{threshold} 次）。"
            "请陛下定夺：继续 / 改方案 / 就此接受。"
        ),
        "escalation_decision": "定夺结果：{decision}。",
        "reassigned": "已改派 {task_id}（原官位 {position_id} 已免）：{reason}",
        "review_ok_default": "符合标准。",
        "review_bad_default": "需要修改。",
        "task_not_found": "任务 {task_id} 不存在。",
        "no_checklist": "任务 {task_id} 还没有清单可确认。",
        "invalid_decision": "无效的定夺选项：{decision}",
        "no_position_for_reassign": "没有可用的在任官位来改派未完成任务。",
        "voided_log": "任务已由陛下作废。",
        "task_voided_error": "任务 {task_id} 已作废。",
        "already_presented": "已呈报的任务是完成记录，不能作废。",
        "no_cabinet": "尚未任命内阁大臣（或内阁还没有指派智能体）：请先完成任命再下旨。",
        "agent_not_found": "智能体 {agent_id} 不存在。",
        "sweep_interrupted": "此任务在应用关闭时被中断。请定夺：继续、改方案，还是就此接受。",
        "test_cli_not_found": "{kind} CLI 在这台机器上没有找到。请先安装，或改用 API 智能体。",
        "test_connected_api": "已连通——模型在 {seconds} 秒内回复了。",
        "test_connected_cli": "已连通——{kind} 在 {seconds} 秒内回复了。",
        "agent_appointed": "这个智能体还担任着官位，请先到任命页解除任命再删除。",
    },
}

_DECISION_ZH = {
    "continue": "继续",
    "adjust_plan": "改方案",
    "accept_as_is": "就此接受",
}


def msg(lang: str | None, key: str, **kw: object) -> str:
    """Format a catalog string for ``lang`` (only zh gets Chinese; the
    backend catalog is zh/en, everything else falls back to English)."""
    table = _CATALOG.get("zh" if (lang or "").startswith("zh") else "en", _CATALOG["en"])
    template = table.get(key) or _CATALOG["en"][key]
    if key == "escalation_decision" and (lang or "").startswith("zh"):
        kw["decision"] = _DECISION_ZH.get(str(kw.get("decision")), kw.get("decision"))
    return template.format(**kw)
