"""HTTP API: streaming chat over Server-Sent Events, plus chat history.

SSE events from POST /api/chat, in order of appearance:
  searching  {"query": str}
  sources    {"sources": [{"title": str, "url": str}, ...]}
  token      {"text": str}
  done       {"model": str, "fallback"?: true}
  error      {"message": str, "code": str}     (instead of done, if something failed)

Errors sent to the client are friendly fixed sentences. Details (including
stack traces) go to the server log only, never to the client.
"""
from __future__ import annotations

import json
import logging
from typing import AsyncIterator
from zoneinfo import ZoneInfo

import httpx
from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from . import config
from .agent import Agent, Done, Searching, Sources, Token
from .fallback_llm import make_llm
from .groq_llm import GroqError
from .llm import LLM
from .memory import Memory
from .tools.providers import make_provider
from .tools.web_search import WebSearch

log = logging.getLogger(__name__)
router = APIRouter()

MAX_MESSAGE_CHARS = 4000


class ConfigError(Exception):
    """Server is missing required configuration (never carries secrets)."""


class Services:
    """Lazily-built dependencies, injectable for tests."""

    def __init__(self, llm: LLM | None = None, search: WebSearch | None = None,
                 memory: Memory | None = None, tz: str | None = None):
        self._llm = llm
        self._search = search
        self._memory = memory
        self.tz_name = tz or config.AGENT_TZ

    @property
    def memory(self) -> Memory:
        if self._memory is None:
            self._memory = Memory(config.MEMORY_DB_PATH)
        return self._memory

    @property
    def search(self) -> WebSearch:
        if self._search is None:
            if config.FAKE_LLM:
                from .fake_mode import DemoProvider

                self._search = WebSearch(DemoProvider())
            else:
                self._search = WebSearch(
                    make_provider(
                        config.TAVILY_API_KEY,
                        ddg_timeout=config.DDG_TIMEOUT,
                        ddg_backend=config.DDG_BACKEND,
                    )
                )
        return self._search

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            if config.FAKE_LLM:
                from .fake_mode import FakeLLM

                self._llm = FakeLLM()
                return self._llm
            if not config.GEMINI_API_KEY:
                raise ConfigError("GEMINI_API_KEY is not set")
            self._llm = make_llm()
        return self._llm

    def agent(self) -> Agent:
        return Agent(self.llm, self.search, self.memory, tz=self.tz_name)


def get_services(request: Request) -> Services:
    return request.app.state.services


# ---- SSE helpers -----------------------------------------------------------

def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def friendly_error(exc: BaseException) -> tuple[str, str]:
    """(code, message) safe to show a user. Never includes exception text."""
    if isinstance(exc, ConfigError):
        return "config", "The server is missing its AI API key. Set GEMINI_API_KEY in .env and restart the server."
    status = None
    if isinstance(exc, APIError):
        status = exc.code
    elif isinstance(exc, GroqError):
        status = exc.status
    if status is not None:
        if status == 429:
            return "rate_limited", "The AI service is busy right now. Please try again in a moment."
        if status >= 500:
            return "unavailable", "The AI service is having trouble right now. Please try again in a moment."
        if status in (401, 403):
            return "auth", "The AI service rejected the server's API key. Check the keys in .env and the server logs."
        return "bad_request", "The AI service rejected the request. This looks like a configuration problem (for example the model name); check the server logs."
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "timeout", "The AI service took too long to respond. Please try again."
    return "internal", "Something went wrong on the server. Please try again."


async def chat_events(agent_factory, message: str) -> AsyncIterator[str]:
    try:
        agent = agent_factory()
        async for ev in agent.chat(message):
            if isinstance(ev, Searching):
                yield sse("searching", {"query": ev.query})
            elif isinstance(ev, Sources):
                yield sse("sources", {"sources": [{"title": s.title, "url": s.url} for s in ev.sources]})
            elif isinstance(ev, Token):
                yield sse("token", {"text": ev.text})
            elif isinstance(ev, Done):
                data: dict = {"model": ev.model}
                if ev.fallback:
                    data["fallback"] = True
                yield sse("done", data)
    except Exception as exc:
        log.exception("chat request failed")  # full details stay on the server
        code, text = friendly_error(exc)
        yield sse("error", {"message": text, "code": code})


# ---- routes ----------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


@router.post("/api/chat")
async def chat(body: ChatRequest, request: Request):
    services = get_services(request)
    message = body.message.strip()
    if not message:
        raise RequestValidationError([])  # whitespace only: same friendly 422
    return StreamingResponse(
        chat_events(services.agent, message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/history")
def history(request: Request):
    services = get_services(request)
    tz = ZoneInfo(services.tz_name)
    unanswered = services.memory.unanswered_ids()
    return {
        "timezone": services.tz_name,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "timestamp": m.timestamp.isoformat(),  # UTC
                "local_time": m.timestamp.astimezone(tz).strftime("%Y-%m-%d %H:%M %Z"),
                # False for a question whose reply failed: shown in the history,
                # but never sent to the model as context.
                "answered": m.id not in unanswered,
            }
            for m in services.memory.all()
        ],
    }


@router.delete("/api/history")
def clear_history(request: Request):
    memory = get_services(request).memory
    count = len(memory.all())
    memory.clear()
    return {"cleared": count}
