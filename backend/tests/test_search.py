import asyncio

import httpx

from app.tools.providers import (
    DuckDuckGoProvider,
    SearchResult,
    TavilyProvider,
    make_provider,
)
from app.tools.web_search import TOOL_SPEC, WebSearch, truncate


def run(coro):
    return asyncio.run(coro)


def R(n, snippet="snippet"):
    return SearchResult(f"Title {n}", f"https://example.com/{n}", snippet)


class FakeProvider:
    name = "fake"

    def __init__(self, results=None, error=None, delay=0.0):
        self.results = results if results is not None else []
        self.error = error
        self.delay = delay
        self.calls = []

    async def search(self, query, recency, max_results):
        self.calls.append((query, recency, max_results))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return list(self.results)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# ---- formatting ----------------------------------------------------------

def test_formats_title_url_and_snippet():
    tool = WebSearch(FakeProvider([R(1, "First snippet"), R(2, "Second snippet")]))
    resp = run(tool.search("python release"))
    assert resp.ok
    assert 'Search results for "python release":' in resp.text
    assert "1. Title 1" in resp.text and "URL: https://example.com/1" in resp.text
    assert "First snippet" in resp.text and "2. Title 2" in resp.text
    assert [s.url for s in resp.sources] == ["https://example.com/1", "https://example.com/2"]


def test_long_snippet_is_cut_to_about_300_chars():
    long = "word " * 200
    resp = run(WebSearch(FakeProvider([R(1, long)])).search("q"))
    snippet_line = [l for l in resp.text.splitlines() if l.startswith("   ") and "URL:" not in l][0]
    assert len(snippet_line.strip()) <= 301
    assert snippet_line.strip().endswith("…")


def test_truncate_keeps_short_text_and_collapses_whitespace():
    assert truncate("a  b\n c") == "a b c"
    assert len(truncate("x" * 1000)) <= 301


def test_max_five_results_and_provider_asked_for_five():
    provider = FakeProvider([R(i) for i in range(1, 9)])
    resp = run(WebSearch(provider).search("q"))
    assert len(resp.sources) == 5
    assert "6. " not in resp.text
    assert provider.calls[0][2] == 5


def test_recency_passed_through_and_shown():
    provider = FakeProvider([R(1)])
    resp = run(WebSearch(provider).search("news", "week"))
    assert provider.calls[0][1] == "week"
    assert "(last week)" in resp.text


# ---- caching -------------------------------------------------------------

def test_cache_hit_within_ten_minutes():
    clock, provider = Clock(), FakeProvider([R(1)])
    tool = WebSearch(provider, clock=clock)
    first = run(tool.search("Python Release"))
    clock.now += 599
    second = run(tool.search("  python   release "))  # same after normalising
    assert len(provider.calls) == 1
    assert not first.cached and second.cached
    assert second.text == first.text


def test_cache_expires_after_ten_minutes():
    clock, provider = Clock(), FakeProvider([R(1)])
    tool = WebSearch(provider, clock=clock)
    run(tool.search("q"))
    clock.now += 601
    run(tool.search("q"))
    assert len(provider.calls) == 2


def test_cache_key_includes_recency():
    provider = FakeProvider([R(1)])
    tool = WebSearch(provider)
    run(tool.search("q", "day"))
    run(tool.search("q", "year"))
    run(tool.search("q"))
    assert len(provider.calls) == 3


def test_errors_and_empty_results_are_not_cached():
    provider = FakeProvider(error=RuntimeError("boom"))
    tool = WebSearch(provider)
    run(tool.search("q"))
    provider.error = None
    provider.results = [R(1)]
    resp = run(tool.search("q"))
    assert resp.ok and "Title 1" in resp.text
    assert len(provider.calls) == 2


# ---- timeout / failure / empty / bad input -------------------------------

def test_timeout_returns_text_error():
    tool = WebSearch(FakeProvider([R(1)], delay=1.0), timeout=0.05)
    resp = run(tool.search("q"))
    assert not resp.ok
    assert resp.text.startswith("Error: Search timed out after 0.05 seconds")
    assert resp.sources == []


def test_provider_failure_returns_text_error_not_exception():
    tool = WebSearch(FakeProvider(error=ConnectionError("network down")))
    resp = run(tool.search("q"))
    assert not resp.ok
    assert "Search failed (fake, ConnectionError: network down)" in resp.text


def test_http_error_status_is_reported():
    err = httpx.HTTPStatusError(
        "429 Too Many Requests",
        request=httpx.Request("POST", "https://api.tavily.com/search"),
        response=httpx.Response(429),
    )
    resp = run(WebSearch(FakeProvider(error=err)).search("q"))
    assert not resp.ok and "HTTPStatusError" in resp.text and "429" in resp.text


def test_empty_results_message():
    resp = run(WebSearch(FakeProvider([])).search("zzzz nothing"))
    assert resp.ok
    assert resp.text.startswith('No results found for "zzzz nothing"')
    assert resp.sources == []


def test_results_without_url_are_dropped():
    resp = run(WebSearch(FakeProvider([SearchResult("t", "", "s")])).search("q"))
    assert resp.text.startswith("No results found")


def test_bad_arguments_return_text_errors():
    tool = WebSearch(FakeProvider([R(1)]))
    assert run(tool.search("")).text.startswith("Error:")
    assert run(tool.search("   ")).text.startswith("Error:")
    assert run(tool.search(None)).text.startswith("Error:")
    bad = run(tool.search("q", "decade"))
    assert bad.text.startswith("Error: Invalid recency") and not bad.ok


def test_never_raises_even_if_provider_returns_garbage():
    class Garbage:
        name = "garbage"

        async def search(self, *a):
            return None  # not iterable

    resp = run(WebSearch(Garbage()).search("q"))
    assert not resp.ok and resp.text.startswith("Error:")


# ---- providers -----------------------------------------------------------

def test_make_provider_chooses_by_key():
    assert make_provider("FAKE-TAVILY-KEY").name == "tavily"
    assert make_provider("").name == "duckduckgo"


def test_tavily_request_and_parsing(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.read().decode()
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": " T ", "url": "https://a.com", "content": "body a"},
                    {"title": "no url", "content": "dropped"},
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw)
    )
    out = run(TavilyProvider("secret-key").search("hello", "month", 5))
    assert out == [SearchResult("T", "https://a.com", "body a")]
    assert seen["url"] == "https://api.tavily.com/search"
    assert seen["auth"] == "Bearer secret-key"
    assert '"time_range":"month"' in seen["body"].replace(" ", "")
    assert '"max_results":5' in seen["body"].replace(" ", "")
    assert "secret-key" not in seen["body"]


def test_tavily_http_error_becomes_tool_text_without_leaking_key(monkeypatch):
    transport = httpx.MockTransport(lambda r: httpx.Response(401, json={"detail": "bad key"}))
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))
    resp = run(WebSearch(TavilyProvider("secret-key")).search("q"))
    assert not resp.ok and "401" in resp.text
    assert "secret-key" not in resp.text


def test_duckduckgo_maps_fields_and_recency(monkeypatch):
    captured = {}

    class FakeDDGS:
        def __init__(self, timeout=None):
            captured["timeout"] = timeout

        def text(self, query, max_results, timelimit, backend):
            captured.update(query=query, max_results=max_results, timelimit=timelimit, backend=backend)
            return [
                {"title": "DDG", "href": "https://d.com", "body": "text"},
                {"title": "skip", "href": "", "body": "x"},
            ]

    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    out = run(DuckDuckGoProvider(timeout=8, backend="duckduckgo,brave").search("q", "week", 5))
    assert out == [SearchResult("DDG", "https://d.com", "text")]
    assert captured == {"timeout": 8, "query": "q", "max_results": 5, "timelimit": "w",
                        "backend": "duckduckgo,brave"}


def test_tool_spec_is_single_web_search_function():
    assert TOOL_SPEC["name"] == "web_search"
    assert TOOL_SPEC["parameters"]["required"] == ["query"]
    assert TOOL_SPEC["parameters"]["properties"]["recency"]["enum"] == [
        "day", "week", "month", "year",
    ]
