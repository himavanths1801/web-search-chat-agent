"""Demo mode (FAKE_LLM=1): a scripted model and canned search results.

For trying the UI without API keys. Nothing here talks to any real service,
and every reply says it is a demo. Trigger words in your message pick the
behaviour: "latest"/"news"/"price"/"search" run a (fake) search, "fallback"
shows the backup-model notice, "error" shows a friendly error, "slow" streams
slowly, "table" shows a markdown table (with citation markers that get stripped). Anything else gets a short scripted markdown reply.
"""
from __future__ import annotations

import asyncio
import re
from typing import AsyncIterator

from google.genai.errors import ServerError

from .llm import FunctionCall, LLMEvent, StepEnd, TextDelta, ToolCalls, Turn
from .tools.providers import SearchResult

SEARCH_WORDS = ("latest", "news", "price", "score", "current", "search", "today")
MODEL = "fake-demo"
FALLBACK_MODEL = "groq:fake-backup"


class DemoProvider:
    """Canned search results, clearly labelled as demo data."""

    name = "demo"

    async def search(self, query: str, recency: str | None, max_results: int) -> list[SearchResult]:
        await asyncio.sleep(0.8)  # long enough to see the "Searching" indicator
        # Title shapes real results have: a trailing domain, a trailing site name, plain.
        return [
            SearchResult(f"Demo forecast for {query} - example.com", "https://example.com/demo-1", "Canned demo snippet."),
            SearchResult(f"Demo source 2: {query} | Example News", "https://news.example.com/demo-2", "Canned demo snippet."),
            SearchResult(f"Demo source 3: {query}", "https://example.com/demo-3", "Canned demo snippet."),
        ][:max_results]


def _words(text: str, delay: float) -> list[str]:
    return re.findall(r"\S+\s*", text)


class FakeLLM:
    async def _say(self, text: str, delay: float) -> AsyncIterator[LLMEvent]:
        for chunk in _words(text, delay):
            yield TextDelta(chunk)
            await asyncio.sleep(delay)

    async def stream(self, system: str, turns: list[Turn], tools_enabled: bool) -> AsyncIterator[LLMEvent]:
        last = turns[-1]
        asked = last.text.lower() if last.role == "user" else ""
        # the question of this turn is the last user turn, even after a tool step
        question = next((t.text for t in reversed(turns) if t.role == "user"), "")
        shown = re.sub(r"^\[[^\]]*\]\s*", "", question.split("\n")[-1])[:90]
        delay = 0.12 if "slow" in question.lower() else 0.03

        if last.role == "tool":
            text = (
                "**Demo mode:** this answer is scripted, built from canned demo results.\n\n"
                f"For “{shown}” the demo search returned three placeholder pages "
                "(see the source chips below). A real run would summarise them here."
            )
            async for ev in self._say(text, delay):
                yield ev
            yield StepEnd(model=MODEL)
            return

        q = question.lower()
        if "error" in q:
            raise ServerError(503, {"error": {"message": "demo error"}})
        if tools_enabled and any(w in q for w in SEARCH_WORDS):
            yield ToolCalls([FunctionCall("web_search", {"query": shown or "demo query"}, None)])
            yield StepEnd(model=MODEL)
            return

        if "table" in q:
            text = (
                "**Demo mode:** a scripted comparison table.\n\n"
                "| City | Conditions | Note |\n|---|---|---|\n"
                "| Bangalore | Mild, showers likely 【1†Demo source 1】 | placeholder |\n"
                "| Delhi | Warm and hazy [2†Demo source 2] | placeholder |\n\n"
                "The values above are placeholders."
            )
            async for ev in self._say(text, delay):
                yield ev
            yield StepEnd(model=MODEL)
            return

        text = (
            "**Demo mode:** this is a scripted reply, not a real model.\n\n"
            f"You asked: “{shown}”\n\n"
            "- Lists, **bold** and `inline code` render as markdown\n"
            "- [Links](https://example.com) open in a new tab\n"
            "- Try words like *latest*, *fallback*, *error* or *slow* in your message"
        )
        fallback = "fallback" in q
        async for ev in self._say(text, delay):
            yield ev
        yield StepEnd(model=FALLBACK_MODEL if fallback else MODEL, fallback=fallback)
