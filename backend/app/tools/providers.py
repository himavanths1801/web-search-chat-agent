"""Search providers behind one small interface.

A provider turns (query, recency) into a list of SearchResult. Providers may
raise on failure: the web_search tool catches everything and turns it into a
plain-text error, so nothing ever propagates into the agent loop.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

import httpx

TAVILY_URL = "https://api.tavily.com/search"
RECENCIES = ("day", "week", "month", "year")
_DDG_TIMELIMIT = {"day": "d", "week": "w", "month": "m", "year": "y"}


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    name: str

    async def search(
        self, query: str, recency: str | None, max_results: int
    ) -> list[SearchResult]: ...


class TavilyProvider:
    name = "tavily"

    def __init__(self, api_key: str, timeout: float = 8.0):
        self._api_key = api_key
        self._timeout = timeout

    async def search(
        self, query: str, recency: str | None, max_results: int
    ) -> list[SearchResult]:
        body: dict = {"query": query, "max_results": max_results, "search_depth": "basic"}
        if recency:
            body["time_range"] = recency
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                TAVILY_URL,
                json=body,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            resp.raise_for_status()
            data = resp.json()
        return [
            SearchResult(
                title=(r.get("title") or "").strip(),
                url=(r.get("url") or "").strip(),
                snippet=(r.get("content") or "").strip(),
            )
            for r in data.get("results", [])
            if r.get("url")
        ]


DEFAULT_DDG_BACKEND = "duckduckgo,brave"


class DuckDuckGoProvider:
    """Free fallback search via the ddgs package.

    ddgs' default backend "auto" shuffles every engine, puts Wikipedia first and
    works through them in small batches, which made searches take 4 to 5 s.
    Here a fixed comma-separated list is used (default: duckduckgo + brave, two
    different underlying providers, run in parallel), with a per-engine timeout.
    """

    name = "duckduckgo"

    def __init__(self, timeout: float = 5.0, backend: str = DEFAULT_DDG_BACKEND):
        self._timeout = timeout
        self._backend = backend

    def _search_sync(
        self, query: str, recency: str | None, max_results: int
    ) -> list[SearchResult]:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        try:
            raw = DDGS(timeout=int(self._timeout)).text(
                query,
                max_results=max_results,
                timelimit=_DDG_TIMELIMIT.get(recency) if recency else None,
                backend=self._backend,
            )
        except DDGSException as exc:
            if "No results found" in str(exc):
                return []  # an empty result, not a failure
            raise
        return [
            SearchResult(
                title=(r.get("title") or "").strip(),
                url=(r.get("href") or "").strip(),
                snippet=(r.get("body") or "").strip(),
            )
            for r in raw
            if r.get("href")
        ]

    async def search(
        self, query: str, recency: str | None, max_results: int
    ) -> list[SearchResult]:
        # ddgs is synchronous; run it in a worker thread so searches can overlap.
        return await asyncio.to_thread(self._search_sync, query, recency, max_results)


def make_provider(
    tavily_api_key: str = "",
    timeout: float = 8.0,
    ddg_timeout: float = 5.0,
    ddg_backend: str = DEFAULT_DDG_BACKEND,
) -> SearchProvider:
    """Tavily when a key is configured (preferred), otherwise DuckDuckGo."""
    if tavily_api_key:
        return TavilyProvider(tavily_api_key, timeout)
    return DuckDuckGoProvider(ddg_timeout, ddg_backend)
