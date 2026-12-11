"""The LLM behind a small interface, plus the Gemini implementation.

The agent loop only knows about `Turn`s and the three stream events below, so
tests can drive it with a scripted fake and no network.
"""
from __future__ import annotations

import json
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
    fallback: bool = False  # model turn produced by the fallback model (set by the agent)


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCalls:
    calls: list[FunctionCall]


@dataclass(frozen=True)
class StepEnd:
    raw: Any = None
    model: str | None = None  # which model produced this step, e.g. "gemini-4-hydrogen"
    fallback: bool = False  # True when this step came from the fallback model


LLMEvent = TextDelta | ToolCalls | StepEnd


class LLM(Protocol):
    def stream(
        self, system: str, turns: list[Turn], tools_enabled: bool
    ) -> AsyncIterator[LLMEvent]:
        """Stream one model step. Must end with a StepEnd event."""
        ...


THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")


def calls_as_text(turn: Turn) -> str:
    lines = [turn.text] if turn.text else []
    for c in turn.calls:
        lines.append(f"[Called {c.name} with arguments: {json.dumps(c.args or {}, ensure_ascii=False)}]")
    return "\n".join(lines)


def results_as_text(turn: Turn) -> str:
    return "\n\n".join(f"[Result of {r.name}]\n{r.text}" for r in turn.results)


def thinking_config_for(model: str, level: str = "low"):
    """Thinking setting for speed.

    Gemini 2.x uses an integer budget (0 = thinking off). Gemini 3 and later
    replaced it with `thinking_level`. Which levels a given model accepts is
    decided by the API, not the SDK: "minimal" is the fastest level in the SDK
    enum, but Gemini 3.8 Flash is documented to reject it, so the default is
    "low" and it can be changed with GEMINI_THINKING_LEVEL.
    """
    from google.genai import types

    m = re.search(r"gemini-(\d+)", model)
    if m and int(m.group(1)) >= 3:
        level = (level or "low").lower()
        if level not in THINKING_LEVELS:
            raise ValueError(
                f"Invalid thinking level {level!r}. Use one of: {', '.join(THINKING_LEVELS)}."
            )
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel[level.upper()])
    return types.ThinkingConfig(thinking_budget=0)


class GeminiLLM:
    """google-genai implementation. Automatic function calling is disabled;
    the agent loop runs tools itself. Thinking is kept to the model's lowest
    valid setting for speed (see thinking_config_for)."""

    def __init__(self, api_key: str, model: str, thinking_level: str = "low"):
        from google import genai

        self.model = model
        self.thinking_level = thinking_level
        thinking_config_for(model, thinking_level)  # fail fast on a bad level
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
    def build_config(
        system: str, tools_enabled: bool, model: str, thinking_level: str = "low"
    ):
        from google.genai import types

        cfg = dict(
            system_instruction=system,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=thinking_config_for(model, thinking_level),
        )
        if tools_enabled:
            cfg["tools"] = [types.Tool(function_declarations=[GeminiLLM.function_declaration()])]
        # Final round (tools_enabled=False): no tool declaration at all, so the
        # model can only answer in text. build_contents then also turns earlier
        # tool calls and results into text, so nothing refers to a tool that is
        # not declared.
        return types.GenerateContentConfig(**cfg)

    @staticmethod
    def build_contents(turns: list[Turn], flatten_tools: bool = False):
        """Turns -> Gemini contents.

        With `flatten_tools` (the final, tools-off round) every earlier function
        call and result is sent as plain text.

        A model turn with function calls but no `raw` was made by another model
        (the fallback), so it has no Gemini thought signature, and Gemini 3+
        rejects such function calls with a 400. Those calls, and the tool results
        that answer them, are sent as plain text instead of structured parts.
        (Google documents a dummy signature, "skip_thought_signature_validator",
        as a last resort, but the SDK sends bytes as base64, which is not the
        documented literal, and Google says it hurts quality; plain text avoids
        both problems.)
        """
        from google.genai import types

        out = []
        foreign_calls = False  # the previous model turn was foreign: text-ify its results
        for t in turns:
            if t.role == "user":
                out.append(types.Content(role="user", parts=[types.Part(text=t.text)]))
                foreign_calls = False
            elif t.role == "model":
                foreign_calls = bool(t.calls) and (t.raw is None or flatten_tools)
                if foreign_calls:
                    out.append(types.Content(role="model", parts=[types.Part(text=calls_as_text(t))]))
                elif t.raw is not None:
                    out.append(t.raw)
                else:
                    out.append(types.Content(role="model", parts=[types.Part(text=t.text)]))
            elif t.role == "tool":
                if foreign_calls:
                    out.append(types.Content(role="user", parts=[types.Part(text=results_as_text(t))]))
                else:
                    parts = [
                        types.Part(
                            function_response=types.FunctionResponse(
                                name=r.name, id=r.id, response={"result": r.text}
                            )
                        )
                        for r in t.results
                    ]
                    out.append(types.Content(role="user", parts=parts))
                foreign_calls = False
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
            contents=self.build_contents(turns, flatten_tools=not tools_enabled),
            config=self.build_config(
                system, tools_enabled, self.model, self.thinking_level
            ),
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
        yield StepEnd(
            raw=types.Content(role="model", parts=parts) if parts else None,
            model=self.model,
        )
