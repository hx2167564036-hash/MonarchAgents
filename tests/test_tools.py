"""Tests for the search/fetch tools (network is mocked, nothing hits the web)."""

from __future__ import annotations

import pytest
import requests

from researchcrew import tools


class FakeResponse:
    def __init__(self, text: str = "", json_data: dict | None = None) -> None:
        self.text = text
        self._json_data = json_data or {}

    def json(self) -> dict:
        return self._json_data

    def raise_for_status(self) -> None:
        return None


def test_html_to_text_strips_tags_and_scripts() -> None:
    page = (
        "<html><head><style>.x{color:red}</style>"
        "<script>var x = 1;</script></head>"
        "<body><h1>Hello</h1><p>World &amp; friends</p></body></html>"
    )
    text = tools.html_to_text(page)
    assert "Hello" in text
    assert "World & friends" in text
    assert "var x" not in text
    assert ".x" not in text
    assert "<h1>" not in text


def test_unwrap_ddg_url() -> None:
    wrapped = "/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=abc"
    assert tools._unwrap_ddg_url(wrapped) == "https://example.com/page"
    assert tools._unwrap_ddg_url("//example.com/x") == "https://example.com/x"
    assert tools._unwrap_ddg_url("https://example.com/y") == "https://example.com/y"


def test_search_web_uses_tavily_when_key_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.delenv("TAVILIO_API_KEY", raising=False)

    def fake_post(url: str, json: dict, timeout: int) -> FakeResponse:
        assert "tavily" in url
        assert json["api_key"] == "test-key"
        assert json["query"] == "multi-agent systems"
        return FakeResponse(
            json_data={
                "results": [
                    {
                        "title": "A paper",
                        "url": "https://example.com/paper",
                        "content": "A summary.",
                    }
                ]
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    results = tools.search_web("multi-agent systems", max_results=5)
    assert len(results) == 1
    assert results[0]["title"] == "A paper"
    assert results[0]["url"] == "https://example.com/paper"


def test_search_web_falls_back_to_duckduckgo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("TAVILIO_API_KEY", raising=False)

    page = (
        '<a class="result__a" href="https://example.com/one">First result</a>'
        '<a class="result__a" href="https://example.com/two">Second result</a>'
    )

    def fake_get(url: str, params: dict, headers: dict, timeout: int) -> FakeResponse:
        assert "duckduckgo" in url
        assert params["q"] == "multi-agent systems"
        return FakeResponse(text=page)

    monkeypatch.setattr(requests, "get", fake_get)
    results = tools.search_web("multi-agent systems", max_results=5)
    assert [r["url"] for r in results] == [
        "https://example.com/one",
        "https://example.com/two",
    ]
    assert results[0]["title"] == "First result"


def test_fetch_url_returns_text_and_truncates(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(url: str, headers: dict, timeout: int) -> FakeResponse:
        assert url == "https://example.com/page"
        return FakeResponse(text="<p>" + "word " * 500 + "</p>")

    monkeypatch.setattr(requests, "get", fake_get)
    text = tools.fetch_url("https://example.com/page", max_chars=100)
    assert len(text) == 100
    assert text.startswith("word")
