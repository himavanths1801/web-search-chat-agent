"""The single tool exposed to the model: web_search.

`WebSearch.search()` never raises. Every failure (bad arguments, timeout,
provider error, no results) comes back as a plain-text message the model can
read and explain to the user.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Callable

from .providers import RECENCIES, SearchProvider, SearchResult

TOOL_NAME = "web_search"
TIMEOUT_SECONDS = 8.0
CACHE_TTL_SECONDS = 600.0
MAX_RESULTS = 5
SNIPPET_CHARS = 300

# Provider-neutral description of the tool; the agent turns it into the
# Gemini function declaration.
TOOL_SPEC = {
    "name": TOOL_NAME,
    "description": (
        "Search the web for current information: news, prices, scores, recent "
        "releases, or anything that may have changed. Returns up to 5 results "
        "with title, URL and a short snippet."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
            "recency": {
                "type": "string",
                "enum": list(RECENCIES),
                "description": "Optional. Only return results from the last day, week, month or year.",
            },
        },
        "required": ["query"],
    },
}


@dataclass(frozen=True)
class SearchResponse:
    """`text` goes to the model. `sources` feeds the UI's source chips."""

    text: str
    sources: list[SearchResult] = field(default_factory=list)
    ok: bool = True
    cached: bool = False


def truncate(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Collapse whitespace and cut to about `limit` chars on a word boundary."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut[limit // 2 :]:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:.-") + "…"


def format_results(query: str, recency: str | None, results: list[SearchResult]) -> str:
    scope = f" (last {recency})" if recency else ""
    lines = [f'Search results for "{query}"{scope}:']
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.title or '(no title)'}")
        lines.append(f"   URL: {r.url}")
        if r.snippet:
            lines.append(f"   {truncate(r.snippet)}")
    return "\n".join(lines)


class WebSearch:
    def __init__(
        self,
        provider: SearchProvider,
        timeout: float = TIMEOUT_SECONDS,
        cache_ttl: float = CACHE_TTL_SECONDS,
        max_results: int = MAX_RESULTS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.provider = provider
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.max_results = max_results
        self._clock = clock
        self._cache: dict[tuple[str, str | None], tuple[float, SearchResponse]] = {}

    async def search(self, query: str, recency: str | None = None) -> SearchResponse:
        try:
            return await self._search(query, recency)
        except Exception as exc:  # last line of defence: never raise into the agent
            return _error(f"Search failed unexpectedly ({type(exc).__name__}).")

    async def _search(self, query, recency) -> SearchResponse:
        if not isinstance(query, str) or not query.strip():
            return _error("web_search needs a non-empty 'query' string.")
        query = " ".join(query.split())
        if recency in ("", None):
            recency = None
        elif recency not in RECENCIES:
            return _error(
                f"Invalid recency {recency!r}. Use one of: {', '.join(RECENCIES)}, or omit it."
            )

        key = (query.lower(), recency)
        hit = self._cache.get(key)
        if hit and self._clock() - hit[0] < self.cache_ttl:
            return SearchResponse(hit[1].text, hit[1].sources, ok=True, cached=True)

        try:
            results = await asyncio.wait_for(
                self.provider.search(query, recency, self.max_results),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            return _error(
                f"Search timed out after {self.timeout:g} seconds. "
                "Answer from your own knowledge if you can, and say the search failed."
            )
        except Exception as exc:
            detail = " ".join(str(exc).split())[:160]
            suffix = f": {detail}" if detail else ""
            return _error(
                f"Search failed ({self.provider.name}, {type(exc).__name__}{suffix}). "
                "Answer from your own knowledge if you can, and say the search failed."
            )

        results = [r for r in results if r.url][: self.max_results]
        if not results:
            return SearchResponse(
                f'No results found for "{query}". Try different keywords, or tell the user nothing was found.',
                [],
                ok=True,
            )

        response = SearchResponse(format_results(query, recency, results), results)
        self._cache[key] = (self._clock(), response)
        return response


def _error(message: str) -> SearchResponse:
    return SearchResponse(f"Error: {message}", [], ok=False)
