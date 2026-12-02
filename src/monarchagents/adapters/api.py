"""API adapter with multi-turn tool loop, reusing ResearchCrew's LLM factory."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage

from researchcrew.llm import get_llm, invoke_with_fallback

from .base import AgentResult


def _add_usage(
    cur_in: int | None,
    cur_out: int | None,
    resp: Any,
) -> tuple[int | None, int | None]:
    meta = getattr(resp, "usage_metadata", None)
    if not isinstance(meta, dict):
        return cur_in, cur_out
    r_in = meta.get("input_tokens")
    r_out = meta.get("output_tokens")
    if r_in is not None:
        cur_in = (cur_in or 0) + int(r_in)
    if r_out is not None:
        cur_out = (cur_out or 0) + int(r_out)
    return cur_in, cur_out


class APIAdapter:
    """Adapter for OpenAI/Anthropic/Ollama-compatible API models with tool loop."""

    def __init__(
        self,
        provider: str = "deepseek",
        model: str | None = None,
        temperature: float = 0.0,
        fallback: tuple[str, str] | None = None,
        custom_providers: dict[str, Any] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.fallback = fallback
        self.custom_providers = custom_providers
        # Per-agent credentials entered in the UI; they take precedence over
        # the provider's *_API_KEY environment variable (see get_llm).
        self.api_key = api_key
        self.base_url = base_url

    def dispatch(
        self,
        prompt: str,
        *,
        cwd: str | None = None,
        timeout: int = 180,
        tools: Any | None = None,
        allowed_tools: list[str] | None = None,
        max_steps: int = 6,
        on_tool_call: Callable[[str, dict[str, Any], str], None] | None = None,
    ) -> AgentResult:
        del cwd, timeout
        llm = get_llm(
            model=self.model,
            provider=self.provider,
            temperature=self.temperature,
            custom_providers=self.custom_providers,
            api_key=self.api_key,
            base_url=self.base_url,
        )
        started = time.perf_counter()
        schemas = tools.to_openai_tools(allowed=allowed_tools) if tools is not None else []
        in_tok: int | None = None
        out_tok: int | None = None
        events: list[dict[str, Any]] = []

        if not schemas:
            resp = invoke_with_fallback(
                llm,
                lambda m: m.invoke(prompt),
                fallback=self.fallback,
                custom_providers=self.custom_providers,
            )
            in_tok, out_tok = _add_usage(in_tok, out_tok, resp)
            model_name = getattr(resp, "model_name", None) or self.model or self.provider
            return AgentResult(
                content=str(getattr(resp, "content", resp)),
                model=f"{self.provider}/{model_name}",
                seconds=round(time.perf_counter() - started, 3),
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

        messages: list[Any] = [HumanMessage(content=prompt)]
        last_resp: Any = None
        for _ in range(max_steps):
            last_resp = invoke_with_fallback(
                llm,
                lambda m, msgs=messages: m.bind_tools(schemas).invoke(msgs),
                fallback=self.fallback,
                custom_providers=self.custom_providers,
            )
            in_tok, out_tok = _add_usage(in_tok, out_tok, last_resp)
            tool_calls = getattr(last_resp, "tool_calls", None) or []
            if not tool_calls:
                break
            messages.append(last_resp)
            for tc in tool_calls:
                name = str(tc.get("name") or "")
                args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                tc_id = str(tc.get("id") or name)
                try:
                    output = tools.execute(name, args, allowed=allowed_tools)
                except Exception as exc:
                    output = f"Tool error ({type(exc).__name__}): {exc}"
                events.append({"tool": name, "args": args, "output": output[:300]})
                if on_tool_call:
                    on_tool_call(name, args, output)
                messages.append(ToolMessage(tool_call_id=tc_id, content=output))

        model_name = getattr(last_resp, "model_name", None) or self.model or self.provider
        return AgentResult(
            content=str(getattr(last_resp, "content", last_resp or "")),
            model=f"{self.provider}/{model_name}",
            seconds=round(time.perf_counter() - started, 3),
            input_tokens=in_tok,
            output_tokens=out_tok,
            events=events,
        )
