import asyncio
import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from app.agent import FALLBACK_ANSWER, Agent, Done, PrefixStripper, Searching, Sources, Token
from app.llm import (
    FunctionCall,
    GeminiLLM,
    StepEnd,
    TextDelta,
    ToolCalls,
    ToolResult,
    Turn,
    thinking_config_for,
)
from app.memory import Memory
from app.tools.providers import SearchResult
from app.tools.web_search import WebSearch

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)  # 21:00 IST, a Thursday


def run(coro):
    return asyncio.run(coro)


def collect(agen):
    async def go():
        return [e async for e in agen]

    return run(go())


# ---- fakes ---------------------------------------------------------------

class ScriptedLLM:
    """Each script entry is the list of events for one model step."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []  # (system, turns snapshot, tools_enabled)

    async def stream(self, system, turns, tools_enabled):
        self.calls.append((system, [dataclasses.replace(t) for t in turns], tools_enabled))
        step = self.steps[len(self.calls) - 1]
        for ev in step:
            yield ev
        yield StepEnd(raw=None)


class FakeProvider:
    name = "fake"

    def __init__(self, delay=0.0):
        self.queries = []
        self.delay = delay

    async def search(self, query, recency, max_results):
        self.queries.append((query, recency))
        if self.delay:
            await asyncio.sleep(self.delay)
        return [SearchResult(f"Result for {query}", f"https://example.com/{query.replace(' ', '-')}", f"about {query}")]


def call(query, name="web_search", **extra):
    return FunctionCall(name, {"query": query, **extra}, id=f"id-{query}")


@pytest.fixture
def env(tmp_path):
    memory = Memory(tmp_path / "m.db")
    provider = FakeProvider()
    return memory, provider


def make_agent(env, steps, **kw):
    memory, provider = env
    llm = ScriptedLLM(steps)
    agent = Agent(llm, WebSearch(provider), memory, tz="Asia/Kolkata", now=lambda: NOW, **kw)
    return agent, llm, memory, provider


# ---- behaviour -----------------------------------------------------------

def test_no_search_needed(env):
    agent, llm, memory, provider = make_agent(
        env, [[TextDelta("A hash map "), TextDelta("stores key-value pairs.")]]
    )
    events = collect(agent.chat("Explain how a hash map works"))

    # the citation filter may move a trailing space into the next chunk; the text is the same
    assert "".join(e.text for e in events if isinstance(e, Token)) == "A hash map stores key-value pairs."
    done = events[-1]
    assert isinstance(done, Done) and done.answer == "A hash map stores key-value pairs."
    assert done.sources == []
    assert provider.queries == []
    assert len(llm.calls) == 1


def test_one_search(env):
    agent, llm, memory, provider = make_agent(
        env,
        [
            [ToolCalls([call("latest python version", recency="month")])],
            [TextDelta("Python 3.14 per example.com.")],
        ],
    )
    events = collect(agent.chat("What is the latest Python version?"))

    kinds = [type(e).__name__ for e in events]
    assert kinds == ["Searching", "Sources", "Token", "Done"]
    assert events[0] == Searching("latest python version")
    assert events[1].sources[0].url == "https://example.com/latest-python-version"
    assert provider.queries == [("latest python version", "month")]
    assert events[-1].sources == events[1].sources

    # second model step received the call and its result
    _, turns, _ = llm.calls[1]
    assert [t.role for t in turns][-2:] == ["model", "tool"]
    assert turns[-2].calls[0].name == "web_search"
    assert "Result for latest python version" in turns[-1].results[0].text
    assert turns[-1].results[0].id == "id-latest python version"


def test_parallel_searches_run_concurrently(env):
    memory, _ = env

    class Barrier:
        """Each search waits until both have started; sequential execution would time out."""

        name = "barrier"

        def __init__(self):
            self.started = 0
            self.both = asyncio.Event()

        async def search(self, query, recency, max_results):
            self.started += 1
            if self.started == 2:
                self.both.set()
            await asyncio.wait_for(self.both.wait(), timeout=2)
            return [SearchResult(query, f"https://x.com/{query}", "s")]

    llm = ScriptedLLM([[ToolCalls([call("alpha"), call("beta")])], [TextDelta("done")]])
    agent = Agent(llm, WebSearch(Barrier()), memory, now=lambda: NOW)
    events = collect(agent.chat("compare alpha and beta"))

    assert [e.query for e in events if isinstance(e, Searching)] == ["alpha", "beta"]
    assert len(events[-1].sources) == 2
    results = llm.calls[1][1][-1].results
    assert [r.name for r in results] == ["web_search", "web_search"]
    assert "alpha" in results[0].text and "beta" in results[1].text


def test_sources_are_deduplicated_across_rounds(env):
    agent, llm, memory, provider = make_agent(
        env,
        [
            [ToolCalls([call("same")])],
            [ToolCalls([call("same", recency="day")])],  # same URL again
            [TextDelta("ok")],
        ],
    )
    events = collect(agent.chat("q"))
    assert len([e for e in events if isinstance(e, Sources)]) == 1
    assert len(events[-1].sources) == 1


def test_round_cap_and_tools_off_on_last_round(env):
    agent, llm, memory, provider = make_agent(
        env,
        [
            [ToolCalls([call("one")])],
            [ToolCalls([call("two")])],
            [TextDelta("Final answer.")],
        ],
    )
    events = collect(agent.chat("keep searching"))
    assert [c[2] for c in llm.calls] == [True, True, False]
    assert events[-1].answer == "Final answer."
    assert [q for q, _ in provider.queries] == ["one", "two"]


def test_model_still_calling_tools_on_last_round_is_ignored(env):
    agent, llm, memory, provider = make_agent(
        env,
        [
            [ToolCalls([call("one")])],
            [ToolCalls([call("two")])],
            [ToolCalls([call("three")])],  # misbehaving: tools are off
        ],
    )
    events = collect(agent.chat("q"))
    assert len(llm.calls) == 3  # hard cap, no fourth round
    assert [q for q, _ in provider.queries] == ["one", "two"]  # 'three' never executed
    # no text came back, but sources were found: an honest answer listing them, not the generic apology
    answer = events[-1].answer
    assert answer.startswith("I searched, but I couldn't turn the results into a reliable answer")
    assert "[Result for one](https://example.com/one)" in answer and "two" in answer


def test_unknown_tool_is_rejected_with_text_error(env):
    agent, llm, memory, provider = make_agent(
        env,
        [
            [ToolCalls([FunctionCall("read_memory", {"key": "x"}, id="m1")])],
            [TextDelta("I can only search the web.")],
        ],
    )
    events = collect(agent.chat("what do you remember?"))
    result = llm.calls[1][1][-1].results[0]
    assert result.text == "Error: unknown tool 'read_memory'. The only available tool is web_search."
    assert provider_untouched(env)
    assert not any(isinstance(e, Searching) for e in events)
    assert events[-1].answer == "I can only search the web."


def provider_untouched(env):
    return env[1].queries == []


def test_timestamps_and_current_time_in_prompt(env):
    memory, _ = env
    memory.add("user", "What is a monad?", datetime(2026, 12, 9, 17, 0, tzinfo=timezone.utc))
    memory.add("assistant", "A monoid in the category of endofunctors.", datetime(2026, 12, 9, 17, 1, tzinfo=timezone.utc))
    agent, llm, _, _ = make_agent(env, [[TextDelta("ok")]])
    collect(agent.chat("thanks"))

    system, turns, tools_enabled = llm.calls[0]
    assert "Thursday, 2026-12-10 21:00 IST" in system
    assert "Asia/Kolkata" in system
    assert "[YYYY-MM-DD HH:MM TZ]" in system and "Never write such a prefix" in system
    assert 'say "I\'m not sure"' in system
    assert "web_search" in system

    # 17:00 UTC on the 9th is 22:30 IST
    assert turns[0] == Turn(role="user", text="[2026-12-09 22:30 IST] What is a monad?")
    assert turns[1].role == "model"
    assert turns[1].text.startswith("[2026-12-09 22:31 IST] A monoid")
    # the current message carries its own timestamp
    assert turns[2].role == "user" and turns[2].text == "[2026-12-10 21:00 IST] thanks"


def test_only_last_20_messages_in_history(env):
    memory, _ = env
    base = NOW - timedelta(days=1)
    for i in range(30):
        memory.add("user" if i % 2 == 0 else "assistant", f"filler {i}", base + timedelta(minutes=i))
    agent, llm, _, _ = make_agent(env, [[TextDelta("ok")]])
    collect(agent.chat("zzz"))
    text = "\n".join(t.text for t in llm.calls[0][1])
    assert "filler 29" in text and "filler 10" in text
    assert "filler 9" not in text and "filler 0" not in text


def test_older_message_is_recalled_into_prompt(env):
    memory, _ = env
    base = NOW - timedelta(days=3)
    memory.add("user", "My dog is called Biscuit and he loves swimming", base)
    memory.add("assistant", "Biscuit is a lovely name.", base + timedelta(seconds=30))  # answered
    for i in range(24):
        memory.add("user" if i % 2 == 0 else "assistant", f"unrelated chat {i}", base + timedelta(minutes=i + 1))
    agent, llm, _, _ = make_agent(env, [[TextDelta("Biscuit!")]])
    collect(agent.chat("What was my dog called?"))

    system, turns, _ = llm.calls[0]
    assert "Older messages from this conversation that may be relevant" in system
    assert "[2025-" not in system
    assert "[2026-12-07 " in system and "user: My dog is called Biscuit" in system
    # recalled message is not duplicated in the recent window
    assert not any("Biscuit" in t.text for t in turns)


def test_no_recall_section_when_nothing_relevant(env):
    agent, llm, _, _ = make_agent(env, [[TextDelta("hi")]])
    collect(agent.chat("hello"))
    assert "Older messages" not in llm.calls[0][0]


def test_answer_and_user_message_stored_but_not_tool_traffic(env):
    agent, llm, memory, provider = make_agent(
        env,
        [[ToolCalls([call("some query")])], [TextDelta("The "), TextDelta("answer.")]],
    )
    collect(agent.chat("question?"))
    msgs = memory.all()
    assert [(m.role, m.content) for m in msgs] == [
        ("user", "question?"),
        ("assistant", "The answer."),
    ]
    assert all(m.timestamp.tzinfo is not None for m in msgs)
    assert msgs[0].timestamp == NOW
    assert not any("example.com" in m.content or "some query" in m.content for m in msgs)


def test_empty_model_output_gets_fallback_and_is_stored(env):
    agent, llm, memory, _ = make_agent(env, [[]])
    events = collect(agent.chat("hello"))
    assert events[-1].answer == FALLBACK_ANSWER
    assert memory.all()[-1].content == FALLBACK_ANSWER


def test_model_echoing_timestamp_prefix_is_stripped(env):
    agent, llm, memory, _ = make_agent(
        env, [[TextDelta("[2026-12-10 "), TextDelta("21:00 IST] Hello there.")]]
    )
    events = collect(agent.chat("hi"))
    assert "".join(e.text for e in events if isinstance(e, Token)) == "Hello there."
    assert memory.all()[-1].content == "Hello there."


def test_consecutive_same_side_history_is_still_merged(env):
    """Defensive: two assistant messages in a row (possible when two requests
    overlap) become one model turn instead of breaking role alternation."""
    memory, _ = env
    memory.add("user", "question one", NOW - timedelta(hours=3))
    memory.add("user", "question two", NOW - timedelta(hours=2))
    memory.add("assistant", "answer one", NOW - timedelta(hours=1, minutes=30))
    memory.add("assistant", "answer two", NOW - timedelta(hours=1))
    agent, llm, _, _ = make_agent(env, [[TextDelta("ok")]])
    collect(agent.chat("third"))
    turns = llm.calls[0][1]
    assert [t.role for t in turns] == ["user", "model", "user"]
    assert "answer one" in turns[1].text and "answer two" in turns[1].text


# ---- PrefixStripper ------------------------------------------------------

def test_prefix_stripper_passthrough_and_brackets():
    s = PrefixStripper()
    assert s.feed("Hello ") == "Hello "
    assert s.feed("[link](x)") == "[link](x)"
    s = PrefixStripper()
    assert s.feed("[1] first footnote") == "[1] first footnote"
    s = PrefixStripper()
    assert s.feed("[incomplete") == ""
    assert s.flush() == "[incomplete"


# ---- Gemini request building (no network) -------------------------------

def test_gemini_exposes_exactly_one_function_declaration():
    cfg = GeminiLLM.build_config("sys", tools_enabled=True, model="gemini-4-hydrogen")
    (tool,) = cfg.tools
    (decl,) = tool.function_declarations
    assert decl.name == "web_search"
    assert decl.parameters_json_schema["required"] == ["query"]
    assert decl.parameters_json_schema["properties"]["recency"]["enum"] == ["day", "week", "month", "year"]
    assert cfg.automatic_function_calling.disable is True
    assert cfg.system_instruction == "sys"


def test_gemini_4_hydrogen_uses_thinking_level_low_not_budget():
    from google.genai import types

    cfg = GeminiLLM.build_config("sys", True, "gemini-4-hydrogen")
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert cfg.thinking_config.thinking_budget is None
    cfg = GeminiLLM.build_config("sys", True, "gemini-3.8-flash")
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW


def test_thinking_level_is_overridable_and_validated():
    from google.genai import types

    tc = thinking_config_for("gemini-4-hydrogen", "MINIMAL")  # case-insensitive
    assert tc.thinking_level == types.ThinkingLevel.MINIMAL
    assert thinking_config_for("gemini-4-hydrogen", "xhigh").thinking_level == types.ThinkingLevel.XHIGH
    with pytest.raises(ValueError, match="Invalid thinking level"):
        thinking_config_for("gemini-4-hydrogen", "fastest")
    with pytest.raises(ValueError):
        GeminiLLM(api_key="dummy", model="gemini-4-hydrogen", thinking_level="nope")
    assert GeminiLLM(api_key="dummy", model="gemini-4-hydrogen", thinking_level="minimal")


def test_thinking_setting_for_gemini_2_5_uses_budget_zero():
    tc = thinking_config_for("gemini-2.5-flash", "high")  # level ignored for 2.x
    assert tc.thinking_budget == 0 and tc.thinking_level is None
    cfg = GeminiLLM.build_config("sys", True, "gemini-2.5-flash")
    assert cfg.thinking_config.thinking_budget == 0


def test_default_model_level_and_env_overrides(monkeypatch):
    import importlib

    import dotenv

    from app import config

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)  # ignore a real .env
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    c = importlib.reload(config)
    assert c.GEMINI_MODEL == "gemini-3.5-flash-lite" and c.GEMINI_THINKING_LEVEL == "low"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "MINIMAL")
    c = importlib.reload(config)
    assert c.GEMINI_MODEL == "gemini-2.5-flash" and c.GEMINI_THINKING_LEVEL == "minimal"

    monkeypatch.setenv("GEMINI_MODEL", "")  # blank values fall back to the defaults
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "")
    c = importlib.reload(config)
    assert c.GEMINI_MODEL == "gemini-3.5-flash-lite" and c.GEMINI_THINKING_LEVEL == "low"
    monkeypatch.undo()
    importlib.reload(config)


def test_gemini_final_round_has_no_tool_declaration_at_all():
    cfg = GeminiLLM.build_config("sys", tools_enabled=False, model="gemini-3.5-flash-lite")
    assert cfg.tools is None and cfg.tool_config is None
    assert cfg.system_instruction == "sys"
    assert cfg.thinking_config.thinking_level is not None  # thinking setting is unchanged


def test_gemini_final_round_sends_all_earlier_tool_traffic_as_text():
    """No tool is declared on the last round, so nothing may refer to one."""
    from google.genai import types

    raw = types.Content(role="model", parts=[types.Part(
        function_call=types.FunctionCall(name="web_search", args={"query": "a"}), thought_signature=b"s")])
    turns = [
        Turn("user", "compare a and b"),
        Turn("model", "", calls=[FunctionCall("web_search", {"query": "a"}, "1"),
                                 FunctionCall("web_search", {"query": "b"}, "2")], raw=raw),
        Turn("tool", results=[ToolResult("web_search", "result a", "1"), ToolResult("web_search", "result b", "2")]),
    ]
    structured = GeminiLLM.build_contents(turns)
    assert structured[1] is raw and structured[2].parts[0].function_response is not None

    flat = GeminiLLM.build_contents(turns, flatten_tools=True)
    assert [c.role for c in flat] == ["user", "model", "user"]
    for c in flat:
        for part in c.parts:
            assert part.function_call is None and part.function_response is None
    assert "result a" in flat[2].parts[0].text and "result b" in flat[2].parts[0].text
    assert '"query": "a"' in flat[1].parts[0].text


def test_gemini_contents_keep_gemini_made_function_calls_structured():
    from google.genai import types

    raw = types.Content(
        role="model",
        parts=[types.Part(function_call=types.FunctionCall(name="web_search", args={"query": "q"}),
                          thought_signature=b"sig")],
    )
    turns = [
        Turn("user", "hi"),
        Turn("model", "", calls=[FunctionCall("web_search", {"query": "q"}, "c1")], raw=raw),
        Turn("tool", results=[ToolResult("web_search", "result text", "c1")]),
    ]
    contents = GeminiLLM.build_contents(turns)
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1] is raw and contents[1].parts[0].thought_signature == b"sig"
    fr = contents[2].parts[0].function_response
    assert fr.name == "web_search" and fr.response == {"result": "result text"}


def test_gemini_contents_turn_foreign_function_calls_into_plain_text():
    """Calls made by another model have no thought signature; Gemini 3+ would
    answer 400. They (and their results) must not be sent as structured parts."""
    turns = [
        Turn("user", "[2026-12-10 21:00 IST] latest python?"),
        Turn("model", "Let me check.", calls=[FunctionCall("web_search", {"query": "latest python"}, None),
                                               FunctionCall("web_search", {"query": "python release"}, None)],
             raw=None, fallback=True),
        Turn("tool", results=[ToolResult("web_search", "Search results for latest python: 3.14", None),
                              ToolResult("web_search", "Search results for python release: 3.14", None)]),
    ]
    contents = GeminiLLM.build_contents(turns)
    assert [c.role for c in contents] == ["user", "model", "user"]
    for c in contents:
        for part in c.parts:
            assert part.function_call is None and part.function_response is None
            assert part.thought_signature is None
    model_text = contents[1].parts[0].text
    assert "Let me check." in model_text
    assert '[Called web_search with arguments: {"query": "latest python"}]' in model_text
    assert '{"query": "python release"}' in model_text
    result_text = contents[2].parts[0].text
    assert "[Result of web_search]" in result_text and "3.14" in result_text


def test_gemini_contents_mix_of_gemini_and_foreign_steps():
    from google.genai import types

    raw = types.Content(role="model", parts=[types.Part(
        function_call=types.FunctionCall(name="web_search", args={"query": "a"}), thought_signature=b"s")])
    turns = [
        Turn("user", "q"),
        Turn("model", "", calls=[FunctionCall("web_search", {"query": "a"}, "1")], raw=raw),
        Turn("tool", results=[ToolResult("web_search", "ra", "1")]),
        Turn("model", "", calls=[FunctionCall("web_search", {"query": "b"}, None)], raw=None, fallback=True),
        Turn("tool", results=[ToolResult("web_search", "rb", None)]),
    ]
    contents = GeminiLLM.build_contents(turns)
    assert contents[2].parts[0].function_response is not None  # Gemini's own step stays structured
    assert contents[3].parts[0].function_call is None and "[Called web_search" in contents[3].parts[0].text
    assert contents[4].parts[0].function_response is None and "rb" in contents[4].parts[0].text


