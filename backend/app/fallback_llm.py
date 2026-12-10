"""Gemini first, Groq only when Gemini is temporarily unavailable.

Falls back on: HTTP 429, HTTP 5xx, or a timeout. Anything else (400 bad
request, 404 bad model name, 401/403 bad key, ...) is a bug or a setup problem
and is raised as-is so it is visible.

A step is only retried on the fallback if the primary produced nothing yet.
If it fails halfway through a streamed answer, the error is raised instead,
because switching models would repeat or contradict text already sent.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
from typing import AsyncIterator

import httpx
from google.genai.errors import APIError

from .llm import LLM, GeminiLLM, LLMEvent, StepEnd, Turn

log = logging.getLogger(__name__)

EVENT_TIMEOUT = 20.0  # seconds to wait for each event from the primary


def is_fallback_error(exc: BaseException) -> bool:
    if isinstance(exc, APIError):
        code = exc.code or 0
        return code == 429 or 500 <= code < 600
    return isinstance(exc, (httpx.TimeoutException, TimeoutError))


class FallbackLLM:
    def __init__(self, primary: LLM, fallback: LLM, event_timeout: float = EVENT_TIMEOUT):
        self.primary = primary
        self.fallback = fallback
        self.event_timeout = event_timeout
        self.last_used = "primary"  # which model served the latest step

    async def stream(
        self, system: str, turns: list[Turn], tools_enabled: bool
    ) -> AsyncIterator[LLMEvent]:
        yielded = False
        agen = self.primary.stream(system, turns, tools_enabled).__aiter__()
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(agen.__anext__(), self.event_timeout)
                except StopAsyncIteration:
                    self.last_used = "primary"
                    return
                yielded = True
                yield ev
        except Exception as exc:
            if yielded or not is_fallback_error(exc):
                raise
            primary_exc = exc
        finally:
            with contextlib.suppress(Exception):
                await agen.aclose()

        log.warning("Primary LLM failed (%s: %s); using fallback", type(primary_exc).__name__, primary_exc)
        self.last_used = "fallback"
        try:
            async for ev in self.fallback.stream(system, turns, tools_enabled):
                if isinstance(ev, StepEnd):
                    ev = dataclasses.replace(ev, fallback=True)
                yield ev
        except Exception as exc:
            raise exc from primary_exc


def make_llm(
    gemini_api_key: str | None = None,
    gemini_model: str | None = None,
    thinking_level: str | None = None,
    groq_api_key: str | None = None,
    groq_model: str | None = None,
) -> LLM:
    """Gemini alone when GROQ_API_KEY is not set (exactly the old behaviour);
    Gemini with a Groq fallback when it is."""
    from . import config
    from .groq_llm import GroqLLM

    gemini = GeminiLLM(
        gemini_api_key if gemini_api_key is not None else config.GEMINI_API_KEY,
        gemini_model or config.GEMINI_MODEL,
        thinking_level or config.GEMINI_THINKING_LEVEL,
    )
    key = groq_api_key if groq_api_key is not None else config.GROQ_API_KEY
    if not key:
        return gemini
    return FallbackLLM(gemini, GroqLLM(key, groq_model or config.GROQ_MODEL))
