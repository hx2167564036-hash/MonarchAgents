"""Web search and page-fetch tools for the Researcher agent.

Search uses the Tavily API when a key is available (``TAVILY_API_KEY`` or
its alias ``TAVILIO_API_KEY``) and falls back to DuckDuckGo's HTML endpoint,
which needs no key. Fetching strips a page down to readable text with only
the standard library and ``requests``.
"""

from __future__ import annotations

import html
import os
import re
import urllib.parse

import requests

TAVILY_API_URL = "https://api.tavily.com/search"
DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"
HEADERS = {"User-Agent": "ResearchCrew/0.1 (multi-agent research assistant)"}
REQUEST_TIMEOUT = 30


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Search the web and return ``[{title, url, snippet}]``.

    Prefers Tavily when an API key is set; otherwise uses DuckDuckGo HTML.
    """
    api_key = os.getenv("TAVILY_API_KEY") or os.getenv("TAVILIO_API_KEY")
    if api_key:
        return _search_tavily(query, api_key, max_results)
    return _search_duckduckgo(query, max_results)


def _search_tavily(query: str, api_key: str, max_results: int) -> list[dict]:
    resp = requests.post(
        TAVILY_API_URL,
        json={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "advanced",
        },
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
        }
        for item in data.get("results", [])[:max_results]
    ]


def _unwrap_ddg_url(href: str) -> str:
    """DuckDuckGo wraps result links as /l/?uddg=<url-encoded target>."""
    parsed = urllib.parse.urlparse(href)
    if parsed.path == "/l/":
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [None])[0]
        if target:
            return target
    if href.startswith("//"):
        return "https:" + href
    return href


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    resp = requests.get(
        DUCKDUCKGO_HTML_URL,
        params={"q": query},
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    pattern = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.DOTALL,
    )
    results: list[dict] = []
    seen: set[str] = set()
    for href, title_html in pattern.findall(resp.text):
        url = _unwrap_ddg_url(html.unescape(href))
        if not url or url in seen:
            continue
        seen.add(url)
        title = re.sub(r"<[^>]+>", "", html.unescape(title_html)).strip()
        snippet = _ddg_snippet(resp.text, href)
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _ddg_snippet(page_html: str, href: str) -> str:
    """Best-effort snippet: the result snippet that follows a result link."""
    match = re.search(
        re.escape(href) + r".{0,2000}?class=\"result__snippet\"[^>]*>(.*?)</a>",
        page_html,
        re.DOTALL,
    )
    if not match:
        return ""
    return re.sub(r"<[^>]+>", "", html.unescape(match.group(1))).strip()


def html_to_text(page_html: str) -> str:
    """Reduce an HTML document to readable plain text."""
    text = re.sub(
        r"<(script|style|noscript)[^>]*>.*?</\1>",
        " ",
        page_html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def fetch_url(url: str, max_chars: int = 8000) -> str:
    """Fetch a URL and return its readable text, truncated to ``max_chars``."""
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return html_to_text(resp.text)[:max_chars]
