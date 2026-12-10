"""The agent loop.

One tool (web_search), run by us, not by the SDK: stream the model, collect
text and function calls, run all calls of a step in parallel, feed the results
back, and repeat for at most MAX_ROUNDS. The last round has tools switched off
so the model has to answer.

Memory is not a tool. Recent messages and keyword-recalled older ones are put
into the prompt automatically, each with its timestamp.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import AsyncIterator, Callable
from zoneinfo import ZoneInfo

from .llm import LLM, FunctionCall, StepEnd, TextDelta, ToolCalls, ToolResult, Turn
from .memory import Memory, Message
from .tools.providers import SearchResult
from .tools.web_search import TOOL_NAME, WebSearch

MAX_ROUNDS = 3
RECENT_MESSAGES = 20
RECALL_K = 5
RECALL_CHARS = 600
FALLBACK_ANSWER = "Sorry, I couldn't produce an answer. Please try again."


# ---- events the API layer will turn into SSE ------------------------------

@dataclass(frozen=True)
class Searching:
    query: str


@dataclass(frozen=True)
class Sources:
    sources: list[SearchResult]  # new, de-duplicated sources from this round


@dataclass(frozen=True)
class Token:
    text: str


@dataclass(frozen=True)
class Done:
    answer: str
    sources: list[SearchResult] = field(default_factory=list)  # all sources of the turn
    model: str | None = None  # model that produced the final step
    fallback: bool = False  # True if any step of this turn used the fallback model


AgentEvent = Searching | Sources | Token | Done


# ---- prompt ---------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a helpful, concise chat assistant. You have exactly one tool: web_search.

Current date and time: {now} (time zone: {tz}). Use this for "today", "now", "this week" and similar.

When to search:
- Answer stable questions (concepts, how things work, maths, code, history, definitions, advice) from your own knowledge. Do not search for them.
- Use web_search only for things that can change or that you cannot know: news, prices, scores, "latest", "current", "today", recent releases, who currently holds a role, and similar.
- You may call web_search several times in one step for independent sub-questions. Use the recency argument when the question is about recent events. You have a small number of search rounds, so make each query specific.

Accuracy:
- When you searched, base your answer only on the search results. Do not add facts from memory that the results do not support. If results are thin or conflict, say so.
- Name the sources you used (site name or page title).
- If you do not know, or the results do not answer the question, say "I'm not sure" instead of guessing. If a search failed, say that it failed.

Style: be concise and direct. Markdown is fine (short lists, bold, links).

Chat history: every message in this conversation is prefixed with [YYYY-MM-DD HH:MM TZ], the time it was sent in the user's time zone. Use these times to answer questions such as "what did I ask and when". Never write such a prefix yourself in your replies.
{recalled}"""


def _stamp(ts: datetime, tz: ZoneInfo) -> str:
    return ts.astimezone(tz).strftime("[%Y-%m-%d %H:%M %Z]")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


class PrefixStripper:
    """Safety net: drops a leading [YYYY-MM-DD HH:MM TZ] if the model writes one
    despite the instructions. Streams through untouched in the normal case."""

    _PREFIX = re.compile(r"^\s*\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}[^\]\n]{0,12}\]\s*")
    _MAX_HOLD = 40

    def __init__(self):
        self._buf = ""
        self._started = False

    def feed(self, chunk: str) -> str:
        if self._started:
            return chunk
        self._buf += chunk
        stripped = self._buf.lstrip()
        if not stripped:
            return ""  # only whitespace so far
        if not stripped.startswith("["):
            return self._release(self._buf)
        m = self._PREFIX.match(self._buf)
        if m:
            return self._release(self._buf[m.end():])
        if "]" in self._buf or len(self._buf) > self._MAX_HOLD:
            return self._release(self._buf)  # a bracket, but not a timestamp
        return ""

    def flush(self) -> str:
        return self._release(self._buf) if not self._started else ""

    def _release(self, text: str) -> str:
        self._started = True
        self._buf = ""
        return text


class Agent:
    def __init__(
        self,
        llm: LLM,
        search: WebSearch,
        memory: Memory,
        tz: str = "Asia/Kolkata",
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        max_rounds: int = MAX_ROUNDS,
        recent_n: int = RECENT_MESSAGES,
        recall_k: int = RECALL_K,
    ):
        self.llm = llm
        self.search = search
        self.memory = memory
        self.tz_name = tz
        self.tz = ZoneInfo(tz)
        self._now = now
        self.max_rounds = max_rounds
        self.recent_n = recent_n
        self.recall_k = recall_k

    # -- prompt assembly --------------------------------------------------

    def build_system(self, recalled: list[Message]) -> str:
        now = self._now().astimezone(self.tz)
        block = ""
        if recalled:
            lines = [
                f"{_stamp(m.timestamp, self.tz)} {m.role}: {_clip(m.content, RECALL_CHARS)}"
                for m in recalled
            ]
            block = (
                "\nOlder messages from this conversation that may be relevant "
                "(retrieved by keyword match, oldest first):\n" + "\n".join(lines) + "\n"
            )
        return SYSTEM_PROMPT.format(
            now=now.strftime("%A, %Y-%m-%d %H:%M %Z"), tz=self.tz_name, recalled=block
        )

    def history_turns(self, messages: list[Message]) -> list[Turn]:
        """Messages as turns, each prefixed with its timestamp. Consecutive
        messages from the same side (e.g. after a failed reply) are merged."""
        turns: list[Turn] = []
        for m in messages:
            role = "user" if m.role == "user" else "model"
            text = f"{_stamp(m.timestamp, self.tz)} {m.content}"
            if turns and turns[-1].role == role:
                turns[-1].text += "\n" + text
            else:
                turns.append(Turn(role=role, text=text))
        return turns

    # -- the loop ---------------------------------------------------------

    async def chat(self, user_text: str) -> AsyncIterator[AgentEvent]:
        recent = self.memory.recent(self.recent_n)
        recalled = (
            self.memory.recall(user_text, before_id=recent[0].id, k=self.recall_k)
            if recent
            else []
        )
        system = self.build_system(recalled)

        sent_at = self._now()
        self.memory.add("user", user_text, sent_at)
        turns = self.history_turns(recent)
        current = Turn(role="user", text=f"{_stamp(sent_at, self.tz)} {user_text}")
        if turns and turns[-1].role == "user":
            turns[-1].text += "\n" + current.text
        else:
            turns.append(current)

        stripper = PrefixStripper()
        answer_parts: list[str] = []
        all_sources: list[SearchResult] = []
        seen_urls: set[str] = set()
        model: str | None = None
        used_fallback = False

        for round_no in range(1, self.max_rounds + 1):
            tools_enabled = round_no < self.max_rounds
            step_text, calls, raw, step_fallback = "", [], None, False

            async for ev in self.llm.stream(system, turns, tools_enabled):
                if isinstance(ev, TextDelta):
                    step_text += ev.text
                    out = stripper.feed(ev.text)
                    if out:
                        answer_parts.append(out)
                        yield Token(out)
                elif isinstance(ev, ToolCalls):
                    calls = list(ev.calls)
                elif isinstance(ev, StepEnd):
                    raw = ev.raw
                    model = ev.model or model
                    step_fallback = ev.fallback
                    used_fallback = used_fallback or ev.fallback

            if not tools_enabled or not calls:
                break  # final answer (calls on a tools-off round are ignored)

            turns.append(Turn(role="model", text=step_text, calls=calls, raw=raw, fallback=step_fallback))
            for c in calls:
                if c.name == TOOL_NAME:
                    yield Searching(str((c.args or {}).get("query", "")))
            results = await asyncio.gather(*(self._run_call(c) for c in calls))

            new_sources = []
            for res, sources in results:
                for s in sources:
                    if s.url not in seen_urls:
                        seen_urls.add(s.url)
                        new_sources.append(s)
            if new_sources:
                all_sources.extend(new_sources)
                yield Sources(new_sources)
            turns.append(Turn(role="tool", results=[r for r, _ in results]))

        tail = stripper.flush()
        if tail:
            answer_parts.append(tail)
            yield Token(tail)
        answer = "".join(answer_parts).strip()
        if not answer:
            answer = FALLBACK_ANSWER
            yield Token(answer)

        # Only the user message and the final answer are stored; tool calls
        # and tool results are not.
        self.memory.add("assistant", answer, self._now())
        yield Done(answer=answer, sources=all_sources, model=model, fallback=used_fallback)

    async def _run_call(self, call: FunctionCall) -> tuple[ToolResult, list[SearchResult]]:
        if call.name != TOOL_NAME:
            text = f"Error: unknown tool '{call.name}'. The only available tool is {TOOL_NAME}."
            return ToolResult(call.name, text, call.id), []
        args = call.args or {}
        resp = await self.search.search(args.get("query"), args.get("recency"))
        return ToolResult(call.name, resp.text, call.id), list(resp.sources)
