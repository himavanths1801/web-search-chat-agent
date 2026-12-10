"""The LLM behind a small interface, plus the Gemini implementation.

The agent loop only knows about `Turn`s and the three stream events below, so
tests can drive it with a scripted fake and no network.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

from .tools.web_search import TOOL_SPEC


@dataclass(frozen=True)
class FunctionCall:
    name: str
    args: dict
    id: str | None = None


@dataclass(frozen=True)
class ToolResult:
    name: str
    text: str
    id: str | None = None


@dataclass
class Turn:
    """role is 'user', 'model' or 'tool' (tool = function results for the model)."""

    role: str
    text: str = ""
    calls: list[FunctionCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    raw: Any = None  # provider-specific original of a model turn, replayed as-is


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCalls:
    calls: list[FunctionCall]


@dataclass(frozen=True)
class StepEnd:
    raw: Any = None


LLMEvent = TextDelta | ToolCalls | StepEnd


class LLM(Protocol):
    def stream(
        self, system: str, turns: list[Turn], tools_enabled: bool
    ) -> AsyncIterator[LLMEvent]:
        """Stream one model step. Must end with a StepEnd event."""
        ...


def thinking_config_for(model: str):
    """Lowest-latency thinking setting the model accepts.

    Gemini 2.x uses an integer budget (0 = thinking off). Gemini 3.x replaced
    it with `thinking_level`; 3.8 Flash does not accept "minimal", so the
    fastest valid level there is "low".
    """
    from google.genai import types

    m = re.search(r"gemini-(\d+)", model)
    if m and int(m.group(1)) >= 3:
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
    return types.ThinkingConfig(thinking_budget=0)


class GeminiLLM:
    """google-genai implementation. Automatic function calling is disabled;
    the agent loop runs tools itself. Thinking is kept to the model's lowest
    valid setting for speed (see thinking_config_for)."""

    def __init__(self, api_key: str, model: str):
        from google import genai

        self.model = model
        self._client = genai.Client(api_key=api_key)

    # -- request building (pure, unit-tested) ---------------------------------

    @staticmethod
    def function_declaration():
        from google.genai import types

        return types.FunctionDeclaration(
            name=TOOL_SPEC["name"],
            description=TOOL_SPEC["description"],
            parameters_json_schema=TOOL_SPEC["parameters"],
        )

    @staticmethod
    def build_config(system: str, tools_enabled: bool, model: str = "gemini-3.8-flash"):
        from google.genai import types

        # The single declaration is always present, so earlier function calls
        # in the history stay valid. "Tools off" is mode NONE: the model is
        # not allowed to call anything and must answer in text.
        mode = "AUTO" if tools_enabled else "NONE"
        return types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[GeminiLLM.function_declaration()])],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=mode)
            ),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=thinking_config_for(model),
        )

    @staticmethod
    def build_contents(turns: list[Turn]):
        from google.genai import types

        out = []
        for t in turns:
            if t.role == "user":
                out.append(types.Content(role="user", parts=[types.Part(text=t.text)]))
            elif t.role == "model":
                if t.raw is not None:
                    out.append(t.raw)
                    continue
                parts = [types.Part(text=t.text)] if t.text else []
                parts += [
                    types.Part(function_call=types.FunctionCall(name=c.name, args=c.args, id=c.id))
                    for c in t.calls
                ]
                out.append(types.Content(role="model", parts=parts))
            elif t.role == "tool":
                parts = [
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=r.name, id=r.id, response={"result": r.text}
                        )
                    )
                    for r in t.results
                ]
                out.append(types.Content(role="user", parts=parts))
            else:
                raise ValueError(f"unknown turn role {t.role!r}")
        return out

    # -- streaming ------------------------------------------------------------

    async def stream(
        self, system: str, turns: list[Turn], tools_enabled: bool
    ) -> AsyncIterator[LLMEvent]:
        from google.genai import types

        calls: list[FunctionCall] = []
        parts: list = []
        stream = await self._client.aio.models.generate_content_stream(
            model=self.model,
            contents=self.build_contents(turns),
            config=self.build_config(system, tools_enabled, self.model),
        )
        async for chunk in stream:
            if not chunk.candidates or not chunk.candidates[0].content:
                continue
            for part in chunk.candidates[0].content.parts or []:
                parts.append(part)
                if part.function_call:
                    fc = part.function_call
                    calls.append(FunctionCall(fc.name, dict(fc.args or {}), fc.id))
                elif part.text and not part.thought:
                    yield TextDelta(part.text)
        if calls:
            yield ToolCalls(calls)
        yield StepEnd(raw=types.Content(role="model", parts=parts) if parts else None)
