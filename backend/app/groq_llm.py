"""Groq as a second LLM, via its OpenAI-compatible chat completions endpoint.

Plain httpx, no SDK. Same interface as GeminiLLM, same single tool.
"""
from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

from .llm import (
    FunctionCall,
    LLMEvent,
    StepEnd,
    TextDelta,
    ToolCalls,
    Turn,
    calls_as_text,
    results_as_text,
)
from .tools.web_search import TOOL_SPEC

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqError(Exception):
    def __init__(self, status: int | None, message: str):
        super().__init__(f"Groq error{f' {status}' if status else ''}: {message}")
        self.status = status
        self.message = message


def openai_tool() -> dict:
    """The single web_search tool in OpenAI function-calling format."""
    return {
        "type": "function",
        "function": {
            "name": TOOL_SPEC["name"],
            "description": TOOL_SPEC["description"],
            "parameters": TOOL_SPEC["parameters"],
        },
    }


def build_messages(system: str, turns: list[Turn], flatten_tools: bool = False) -> list[dict]:
    """Turns -> OpenAI chat messages. Gemini's raw parts are ignored; tool call
    ids are generated when missing so calls and results stay paired.

    With `flatten_tools` (the final round, sent without any tool definitions)
    earlier tool calls and results become plain text, so no message refers to a
    tool that is not declared."""
    messages: list[dict] = [{"role": "system", "content": system}]
    pending_ids: list[str] = []
    counter = 0
    for t in turns:
        if t.role == "user":
            messages.append({"role": "user", "content": t.text})
        elif t.role == "model":
            if flatten_tools and t.calls:
                messages.append({"role": "assistant", "content": calls_as_text(t)})
                continue
            msg: dict = {"role": "assistant", "content": t.text or None}
            if t.calls:
                pending_ids = []
                tool_calls = []
                for c in t.calls:
                    cid = c.id or f"call_{counter}"
                    counter += 1
                    pending_ids.append(cid)
                    tool_calls.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.args or {})},
                        }
                    )
                msg["tool_calls"] = tool_calls
            messages.append(msg)
        elif t.role == "tool":
            if flatten_tools:
                messages.append({"role": "user", "content": results_as_text(t)})
                continue
            for i, r in enumerate(t.results):
                cid = pending_ids[i] if i < len(pending_ids) else (r.id or f"call_{counter}")
                messages.append(
                    {"role": "tool", "tool_call_id": cid, "name": r.name, "content": r.text}
                )
        else:
            raise ValueError(f"unknown turn role {t.role!r}")
    return messages


class GroqLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._api_key = api_key
        self.model = model
        self._timeout = timeout
        self._transport = transport  # tests inject a mock transport

    def build_payload(self, system: str, turns: list[Turn], tools_enabled: bool) -> dict:
        payload = {
            "model": self.model,
            "messages": build_messages(system, turns, flatten_tools=not tools_enabled),
            "stream": True,
        }
        if tools_enabled:
            payload["tools"] = [openai_tool()]
            payload["tool_choice"] = "auto"
        # Final round: no tool definitions at all, so the model can only answer in text.
        return payload

    async def stream(
        self, system: str, turns: list[Turn], tools_enabled: bool
    ) -> AsyncIterator[LLMEvent]:
        payload = self.build_payload(system, turns, tools_enabled)
        partial: dict[int, dict] = {}  # tool call index -> {id, name, args}

        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            async with client.stream(
                "POST",
                GROQ_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise GroqError(resp.status_code, _error_message(body))
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if "error" in chunk:
                        raise GroqError(None, _error_message(json.dumps(chunk)))
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield TextDelta(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            slot = partial.setdefault(
                                tc.get("index", 0), {"id": None, "name": "", "args": ""}
                            )
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["args"] += fn["arguments"]

        calls = []
        for idx in sorted(partial):
            slot = partial[idx]
            try:
                args = json.loads(slot["args"]) if slot["args"] else {}
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}  # web_search will answer with a "needs a query" text error
            calls.append(FunctionCall(slot["name"], args, slot["id"]))
        if calls:
            yield ToolCalls(calls)
        yield StepEnd(raw=None, model=f"groq:{self.model}")


def _error_message(body: str) -> str:
    try:
        data = json.loads(body)
        err = data.get("error", data)
        msg = err.get("message") if isinstance(err, dict) else str(err)
        return " ".join(str(msg or body).split())[:300]
    except (json.JSONDecodeError, AttributeError):
        return " ".join(body.split())[:300]
