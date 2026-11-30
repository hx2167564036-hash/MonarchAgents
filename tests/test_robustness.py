"""Tests for the robustness fixes from the first real end-to-end run.

- Transient connection errors (dropped connections, timeouts, 5xx) are
  retried on the same model (2 retries, backoff 2s then 5s) and then
  handed to the fallback; auth errors fail fast with no retry.
- A Researcher whose first search returns no results retries once with
  a simpler query (the sub-task title) before giving up.

All LLM and network calls are mocked; no API key and no network access
are needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from researchcrew.agents import researcher_node
from researchcrew.llm import invoke_with_fallback, is_transient_error

QUESTION = "What is the state of multi-agent systems in 2026?"

RESEARCHER_CONFIG = {
    "provider": "deepseek",
    "agents": {
        "researcher": {"provider": "deepseek", "model": "deepseek-chat"},
    },
}


class _ConnectionError(Exception):
    """Stand-in for openai.APIConnectionError / httpx transport errors."""


class _AuthenticationError(Exception):
    """Stand-in for openai.AuthenticationError (401)."""


class _FlakyLLM:
    """Chat model that fails the first ``fail_times`` calls, then succeeds."""

    def __init__(self, fail_times: int, message: str = "Connection error.") -> None:
        self._fail_times = fail_times
        self._message = message
        self.calls = 0

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise _ConnectionError(self._message)
        return SimpleNamespace(content="ok", usage_metadata=None)


# --- Transient-error classification -----------------------------------------


def test_transient_error_classification() -> None:
    """Connection/timeout/5xx errors are transient; auth/400/404/429 are not."""
    assert is_transient_error(
        _ConnectionError("Server disconnected without sending a response.")
    )
    assert is_transient_error(RuntimeError("Error code: 503 - Service Unavailable."))
    assert is_transient_error(RuntimeError("Request timed out after 30s."))
    assert not is_transient_error(
        _AuthenticationError("Error code: 401 - Incorrect API key provided.")
    )
    assert not is_transient_error(ValueError("Error code: 400 - Bad request."))
    assert not is_transient_error(RuntimeError("Error code: 404 - Not found."))
    assert not is_transient_error(RuntimeError("Rate limit exceeded (429)."))
    # A context-length message mentioning 15000 tokens is not a 500.
    assert not is_transient_error(
        RuntimeError(
            "This model's maximum context length is 8192 tokens, "
            "however you requested 15000 tokens."
        )
    )


# --- Transient retries in invoke_with_fallback ------------------------------


def test_connection_error_retried_then_succeeds() -> None:
    """A transient error on the first attempt is retried and succeeds."""
    llm = _FlakyLLM(fail_times=1)
    sleeps: list[float] = []
    result = invoke_with_fallback(
        llm, lambda m: m.invoke("hello"), sleep=sleeps.append
    )
    assert result.content == "ok"
    assert llm.calls == 2  # first attempt + one retry
    assert sleeps == [2.0]


def test_persistent_connection_error_falls_back_then_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient error that survives retries goes to the fallback; if the
    fallback also fails, the last error (from the fallback) is raised."""
    primary = _FlakyLLM(fail_times=999, message="primary connection error")
    fallback_llm = _FlakyLLM(fail_times=999, message="fallback connection error")
    built: dict = {}

    def _fake_get_llm(
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.0,
        custom_providers: dict | None = None,
    ):
        built["provider"] = provider
        built["model"] = model
        return fallback_llm

    monkeypatch.setattr("researchcrew.llm.get_llm", _fake_get_llm)
    sleeps: list[float] = []
    with pytest.raises(_ConnectionError, match="fallback connection error"):
        invoke_with_fallback(
            primary,
            lambda m: m.invoke("hello"),
            fallback={"provider": "openai", "model": "gpt-4o-mini"},
            sleep=sleeps.append,
        )
    assert built == {"provider": "openai", "model": "gpt-4o-mini"}
    assert primary.calls == 3  # 1 + 2 retries on the primary
    assert fallback_llm.calls == 3  # 1 + 2 retries on the fallback too
    assert sleeps == [2.0, 5.0, 2.0, 5.0]


def test_auth_error_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 401 auth error fails fast: no retry, no fallback, no backoff."""

    class _AuthLLM:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, prompt: str) -> SimpleNamespace:
            self.calls += 1
            raise _AuthenticationError(
                "Error code: 401 - Incorrect API key provided."
            )

    llm = _AuthLLM()
    built: dict = {}
    monkeypatch.setattr(
        "researchcrew.llm.get_llm",
        lambda *a, **k: built.setdefault("called", True),
    )
    sleeps: list[float] = []
    with pytest.raises(_AuthenticationError, match="401"):
        invoke_with_fallback(
            llm,
            lambda m: m.invoke("hello"),
            fallback={"provider": "openai", "model": "gpt-4o-mini"},
            sleep=sleeps.append,
        )
    assert llm.calls == 1
    assert sleeps == []
    assert built == {}  # fallback was never constructed


# --- Researcher search retry ------------------------------------------------


class _ResearcherFakeLLM:
    """Canned chat model that records the prompts it was given."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        return SimpleNamespace(
            content="Mock finding summary.",
            usage_metadata={"input_tokens": 100, "output_tokens": 50},
        )


class _FakeSearch:
    """Search stub returning a canned result list per call, in order."""

    def __init__(self, results_by_call: list[list[dict]]) -> None:
        self._results = list(results_by_call)
        self.queries: list[str] = []

    def __call__(self, query: str, max_results: int = 5) -> list[dict]:
        self.queries.append(query)
        if self._results:
            return self._results.pop(0)
        return []


def _researcher_state() -> dict:
    return {
        "question": QUESTION,
        "subtask": {
            "id": "T2",
            "title": "Evaluation benchmarks",
            "query": "multi-agent system evaluation benchmarks 2026",
            "description": "How multi-agent systems are evaluated.",
        },
        "escalations": [],
    }


def test_researcher_retries_search_with_title(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """First search empty -> retry with the sub-task title; retry's results used."""
    fake_search = _FakeSearch(
        [
            [],
            [
                {
                    "title": "Retry result",
                    "url": "https://example.com/retry",
                    "snippet": "Retry snippet.",
                },
            ],
        ]
    )
    fake_llm = _ResearcherFakeLLM()
    monkeypatch.setattr("researchcrew.agents.search_web", fake_search)
    monkeypatch.setattr(
        "researchcrew.agents.fetch_url",
        lambda url, max_chars=8000: "Mock page text.",
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: fake_llm
    )

    result = researcher_node(_researcher_state(), app_config=RESEARCHER_CONFIG)

    assert fake_search.queries == [
        "multi-agent system evaluation benchmarks 2026",
        "Evaluation benchmarks",
    ]
    # Only the URLs actually returned are recorded as sources.
    assert result["findings"][0]["sources"] == ["https://example.com/retry"]
    # The summary was written from the retry's evidence.
    assert "https://example.com/retry" in fake_llm.prompts[0]
    out = capsys.readouterr().out
    assert (
        "Search returned no results for T2, retrying with a simpler query..."
        in out
    )


def test_researcher_gives_up_after_retry_also_empty(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Retry also empty -> the finding says so; no third search is made."""
    fake_search = _FakeSearch([[], []])
    fake_llm = _ResearcherFakeLLM()
    monkeypatch.setattr("researchcrew.agents.search_web", fake_search)
    monkeypatch.setattr(
        "researchcrew.agents.fetch_url",
        lambda url, max_chars=8000: "Mock page text.",
    )
    monkeypatch.setattr(
        "researchcrew.agents.get_llm_for_role", lambda *a, **k: fake_llm
    )

    result = researcher_node(_researcher_state(), app_config=RESEARCHER_CONFIG)

    assert len(fake_search.queries) == 2
    assert fake_search.queries[1] == "Evaluation benchmarks"
    assert result["findings"][0]["sources"] == []
    # The summary was written from the "(no search results)" evidence.
    assert "(no search results)" in fake_llm.prompts[0]
    out = capsys.readouterr().out
    assert (
        "Search returned no results for T2, retrying with a simpler query..."
        in out
    )
