import asyncio
import json

import httpx
import pytest
from google.genai import errors as gerrors

from app.agent import Agent, Done
from app.fallback_llm import FallbackLLM, is_fallback_error, make_llm
from app.groq_llm import GROQ_URL, GroqError, GroqLLM, build_messages, openai_tool
from app.llm import FunctionCall, GeminiLLM, StepEnd, TextDelta, ToolCalls, ToolResult, Turn
from app.memory import Memory
from app.tools.providers import SearchResult
from app.tools.web_search import TOOL_SPEC, WebSearch


def run(coro):
    return asyncio.run(coro)


def collect(agen):
    async def go():
        return [e async for e in agen]

    return run(go())


class FakeLLM:
    """Yields `events` then StepEnd; or raises `error` (after `events` if both given)."""

    def __init__(self, events=(), error=None, delay=0.0):
        self.events = list(events)
        self.error = error
        self.delay = delay
        self.calls = 0

    async def stream(self, system, turns, tools_enabled):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        for ev in self.events:
            yield ev
        if self.error:
            raise self.error
        yield StepEnd()


def stream(llm):
    return llm.stream("sys", [Turn("user", "hi")], True)


# ---- fallback policy -------------------------------------------------------

@pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
def test_falls_back_on_429_and_5xx(code):
    primary = FakeLLM(error=gerrors.APIError(code, {"error": {"message": "x"}}))
    fallback = FakeLLM([TextDelta("from groq")])
    llm = FallbackLLM(primary, fallback)
    events = collect(stream(llm))
    assert events[0] == TextDelta("from groq")
    assert fallback.calls == 1
    assert [e for e in events if isinstance(e, StepEnd)][-1].fallback is True


def test_falls_back_on_timeout_exceptions():
    for exc in (httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow"), TimeoutError()):
        fallback = FakeLLM([TextDelta("ok")])
        collect(stream(FallbackLLM(FakeLLM(error=exc), fallback)))
        assert fallback.calls == 1


def test_falls_back_when_primary_is_too_slow():
    primary = FakeLLM([TextDelta("late")], delay=1.0)
    fallback = FakeLLM([TextDelta("fast")])
    llm = FallbackLLM(primary, fallback, event_timeout=0.05)
    events = collect(stream(llm))
    assert events[0] == TextDelta("fast")
    assert [e for e in events if isinstance(e, StepEnd)][-1].fallback is True


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_no_fallback_on_client_errors(code):
    exc = gerrors.ClientError(code, {"error": {"message": "bad model name"}})
    fallback = FakeLLM([TextDelta("should not run")])
    with pytest.raises(gerrors.ClientError) as info:
        collect(stream(FallbackLLM(FakeLLM(error=exc), fallback)))
    assert info.value.code == code
    assert fallback.calls == 0


def test_no_fallback_on_unexpected_errors():
    fallback = FakeLLM([TextDelta("x")])
    with pytest.raises(ValueError):
        collect(stream(FallbackLLM(FakeLLM(error=ValueError("bug")), fallback)))
    assert fallback.calls == 0


def test_no_fallback_once_text_was_streamed():
    primary = FakeLLM([TextDelta("partial ")], error=gerrors.ServerError(503, {}))
    fallback = FakeLLM([TextDelta("duplicate")])
    seen = []

    async def go():
        async for ev in stream(FallbackLLM(primary, fallback)):
            seen.append(ev)

    with pytest.raises(gerrors.ServerError):
        run(go())
    assert seen == [TextDelta("partial ")]  # nothing from the fallback was mixed in
    assert fallback.calls == 0


def test_primary_success_never_touches_fallback():
    fallback = FakeLLM([TextDelta("no")])
    llm = FallbackLLM(FakeLLM([TextDelta("gemini")]), fallback)
    events = collect(stream(llm))
    assert events[0] == TextDelta("gemini")
    assert fallback.calls == 0 and [e for e in events if isinstance(e, StepEnd)][-1].fallback is False


def test_both_failing_raises_fallback_error_chained_to_primary():
    primary_err = gerrors.APIError(429, {"error": {"message": "quota"}})
    llm = FallbackLLM(FakeLLM(error=primary_err), FakeLLM(error=GroqError(500, "down")))
    with pytest.raises(GroqError) as info:
        collect(stream(llm))
    assert info.value.__cause__ is primary_err


def test_is_fallback_error_classification():
    assert is_fallback_error(gerrors.APIError(429, {}))
    assert is_fallback_error(gerrors.ServerError(500, {}))
    assert not is_fallback_error(gerrors.ClientError(400, {}))
    assert not is_fallback_error(gerrors.ClientError(404, {}))
    assert is_fallback_error(httpx.ReadTimeout("t"))
    assert not is_fallback_error(httpx.ConnectError("refused"))
    assert not is_fallback_error(RuntimeError("x"))


def test_make_llm_without_groq_key_is_plain_gemini():
    llm = make_llm("gem-key", "gemini-4-hydrogen", "low", groq_api_key="")
    assert isinstance(llm, GeminiLLM)  # behaves exactly as before


def test_make_llm_with_groq_key_wraps_gemini_first():
    llm = make_llm("gem-key", "gemini-4-hydrogen", "low", groq_api_key="gsk-x", groq_model="m")
    assert isinstance(llm, FallbackLLM)
    assert isinstance(llm.primary, GeminiLLM) and llm.primary.model == "gemini-4-hydrogen"
    assert isinstance(llm.fallback, GroqLLM) and llm.fallback.model == "m"


def test_groq_settings_read_from_env(monkeypatch):
    import importlib

    import dotenv

    from app import config

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    c = importlib.reload(config)
    assert c.GROQ_API_KEY == "" and c.GROQ_MODEL == "llama-3.3-70b-versatile"
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "other-model")
    c = importlib.reload(config)
    assert c.GROQ_API_KEY == "k" and c.GROQ_MODEL == "other-model"
    monkeypatch.undo()
    importlib.reload(config)


# ---- Groq request building --------------------------------------------------

def test_single_tool_in_openai_format_from_tool_spec():
    tool = openai_tool()
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "web_search"
    assert tool["function"]["description"] == TOOL_SPEC["description"]
    assert tool["function"]["parameters"] == TOOL_SPEC["parameters"]


def test_payload_has_tools_until_the_final_round_which_has_none_at_all():
    g = GroqLLM("k", "some-model")
    on = g.build_payload("sys", [Turn("user", "hi")], tools_enabled=True)
    off = g.build_payload("sys", [Turn("user", "hi")], tools_enabled=False)
    assert on["model"] == "some-model" and on["stream"] is True
    assert on["tool_choice"] == "auto" and len(on["tools"]) == 1
    assert "tools" not in off and "tool_choice" not in off  # no tool declaration whatsoever


def test_groq_final_round_turns_tool_traffic_into_plain_text_messages():
    turns = [
        Turn("user", "compare a and b"),
        Turn("model", "", calls=[FunctionCall("web_search", {"query": "a"}, "c1"),
                                 FunctionCall("web_search", {"query": "b"}, None)]),
        Turn("tool", results=[ToolResult("web_search", "result a", "c1"), ToolResult("web_search", "result b", None)]),
    ]
    msgs = build_messages("SYS", turns, flatten_tools=True)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert not any("tool_calls" in m or m["role"] == "tool" for m in msgs)
    assert "result a" in msgs[3]["content"] and "result b" in msgs[3]["content"]
    assert '"query": "a"' in msgs[2]["content"]
    # earlier rounds keep the structured format
    assert any("tool_calls" in m for m in build_messages("SYS", turns))


def test_messages_pair_tool_calls_with_results_and_generate_missing_ids():
    turns = [
        Turn("user", "[2026-12-10 21:00 IST] compare a and b"),
        Turn("model", "", calls=[FunctionCall("web_search", {"query": "a"}, None),
                                 FunctionCall("web_search", {"query": "b"}, "given-id")],
             raw=object()),
        Turn("tool", results=[ToolResult("web_search", "res a", None),
                              ToolResult("web_search", "res b", "given-id")]),
    ]
    msgs = build_messages("SYS", turns)
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1] == {"role": "user", "content": "[2026-12-10 21:00 IST] compare a and b"}
    calls = msgs[2]["tool_calls"]
    assert msgs[2]["role"] == "assistant" and msgs[2]["content"] is None
    assert [c["id"] for c in calls] == ["call_0", "given-id"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "a"}
    assert [(m["role"], m["tool_call_id"], m["content"]) for m in msgs[3:]] == [
        ("tool", "call_0", "res a"),
        ("tool", "given-id", "res b"),
    ]


# ---- Groq streaming ---------------------------------------------------------

def sse(*chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def delta(**d):
    return {"choices": [{"index": 0, "delta": d}]}


def groq_with(handler):
    return GroqLLM("gsk-secret", "m", transport=httpx.MockTransport(handler))


def test_groq_streams_text_and_sends_expected_request():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return sse(delta(role="assistant"), delta(content="Hel"), delta(content="lo"))

    events = collect(stream(groq_with(handler)))
    assert [e for e in events if isinstance(e, TextDelta)] == [TextDelta("Hel"), TextDelta("lo")]
    assert isinstance(events[-1], StepEnd)
    assert seen["url"] == GROQ_URL
    assert seen["auth"] == "Bearer gsk-secret"
    assert seen["body"]["messages"][0]["role"] == "system"
    assert "gsk-secret" not in json.dumps(seen["body"])


def test_groq_assembles_streamed_parallel_tool_calls():
    def handler(request):
        return sse(
            delta(tool_calls=[{"index": 0, "id": "c0", "type": "function",
                               "function": {"name": "web_search", "arguments": ""}}]),
            delta(tool_calls=[{"index": 0, "function": {"arguments": '{"query": "py'}}]),
            delta(tool_calls=[{"index": 1, "id": "c1", "type": "function",
                               "function": {"name": "web_search", "arguments": '{"query":"go"}'}}]),
            delta(tool_calls=[{"index": 0, "function": {"arguments": 'thon", "recency": "week"}'}}]),
        )

    events = collect(stream(groq_with(handler)))
    (tc,) = [e for e in events if isinstance(e, ToolCalls)]
    assert tc.calls == [
        FunctionCall("web_search", {"query": "python", "recency": "week"}, "c0"),
        FunctionCall("web_search", {"query": "go"}, "c1"),
    ]


def test_groq_bad_tool_arguments_become_empty_args_not_a_crash():
    def handler(request):
        return sse(delta(tool_calls=[{"index": 0, "id": "c", "function": {"name": "web_search", "arguments": "{oops"}}]))

    (tc,) = [e for e in collect(stream(groq_with(handler))) if isinstance(e, ToolCalls)]
    assert tc.calls[0].args == {}


def test_groq_http_error_raises_groqerror_without_leaking_key():
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "Rate limit reached"}})

    with pytest.raises(GroqError) as info:
        collect(stream(groq_with(handler)))
    assert info.value.status == 429 and "Rate limit reached" in str(info.value)
    assert "gsk-secret" not in str(info.value)


# ---- end to end through the agent ------------------------------------------

class Provider:
    name = "fake"

    async def search(self, query, recency, max_results):
        return [SearchResult("T", "https://example.com/x", "s")]


def test_agent_fallback_is_sticky_within_a_request_and_stores_answer(tmp_path):
    # Gemini is rate limited on every step; Groq does a search, then answers.
    primary = FakeLLM(error=gerrors.APIError(429, {"error": {"message": "quota"}}))

    class GroqScript:
        def __init__(self):
            self.n = 0

        async def stream(self, system, turns, tools_enabled):
            self.n += 1
            if self.n == 1:
                yield ToolCalls([FunctionCall("web_search", {"query": "q"}, None)])
            else:
                yield TextDelta("Answer via Groq.")
            yield StepEnd()

    memory = Memory(tmp_path / "m.db")
    agent = Agent(FallbackLLM(primary, GroqScript()), WebSearch(Provider()), memory)
    events = collect(agent.chat("what is new?"))
    assert isinstance(events[-1], Done) and events[-1].answer == "Answer via Groq."
    assert primary.calls == 1  # sticky: after the first fallback, later steps skip Gemini
    assert [m.role for m in memory.all()] == ["user", "assistant"]
