"""The live bug: Gemini 503 -> Groq made a tool call -> the next step tried Gemini
again, which answered 400 (the Groq function call had no thought signature).
Within one request, once the fallback has been used, Gemini must not be asked again."""
import asyncio

import pytest
from google.genai import errors as gerrors

from app.agent import Agent, Done, Searching
from app.fallback_llm import FallbackLLM
from app.llm import FunctionCall, StepEnd, TextDelta, ToolCalls
from app.memory import Memory
from app.tools.providers import SearchResult
from app.tools.web_search import WebSearch


class Provider:
    name = "fake"

    async def search(self, query, recency, max_results):
        return [SearchResult(f"R {query}", f"https://example.com/{query}", "s")]


def last_user_text(turns):
    return next(t.text for t in reversed(turns) if t.role == "user")


def has_foreign_calls(turns):
    return any(t.role == "model" and t.calls and t.raw is None for t in turns)


class FakeGemini:
    """Behaviour chosen per question: 'A...' -> 503 on every call (rate-limited/down),
    'B...' -> works (tool call, then answer), anything else -> plain answer.
    Like the real API, it answers 400 if asked to continue another model's tool calls."""

    def __init__(self, hooks=None):
        self.calls = []  # (question, number of model turns so far)
        self.hooks = hooks or {}

    async def stream(self, system, turns, tools_enabled):
        q = last_user_text(turns)
        step = sum(1 for t in turns if t.role == "model")
        self.calls.append((q, step))
        if has_foreign_calls(turns):
            raise gerrors.ClientError(400, {"error": {"message": "Function call is missing a thought_signature"}})
        if hook := self.hooks.get((q, step)):
            await hook()
        if "A:" in q:
            raise gerrors.ServerError(503, {"error": {"message": "overloaded"}})
        if "B:" in q and step == 0 and tools_enabled:
            yield ToolCalls([FunctionCall("web_search", {"query": "b-query"}, "g1")])
        else:
            yield TextDelta("gemini answer")
        yield StepEnd(raw=object() if (step == 0 and "B:" in q) else None, model="gemini-4-hydrogen")


class FakeGroq:
    def __init__(self, hooks=None):
        self.calls = []
        self.hooks = hooks or {}

    async def stream(self, system, turns, tools_enabled):
        q = last_user_text(turns)
        step = sum(1 for t in turns if t.role == "model")
        self.calls.append((q, step))
        if hook := self.hooks.get((q, step)):
            await hook()
        if step == 0 and tools_enabled:
            yield ToolCalls([FunctionCall("web_search", {"query": "groq-query"}, None)])
        else:
            yield TextDelta("groq answer")
        yield StepEnd(model="groq:some-model")


def agent_for(llm, tmp_path, name="m.db"):
    return Agent(llm, WebSearch(Provider()), Memory(tmp_path / name))


async def run_chat(agent, text):
    return [e async for e in agent.chat(text)]


def run(coro):
    return asyncio.run(coro)


def test_after_gemini_503_groq_tool_call_then_step_two_stays_on_groq(tmp_path):
    gemini, groq = FakeGemini(), FakeGroq()
    agent = agent_for(FallbackLLM(gemini, groq), tmp_path)

    events = run(run_chat(agent, "A: what is the latest python?"))

    assert len(gemini.calls) == 1, "Gemini must be tried once (step 1) and never again in this request"
    assert [step for _, step in groq.calls] == [0, 1]  # step 1 AND step 2 on Groq
    assert any(isinstance(e, Searching) and e.query == "groq-query" for e in events)
    done = events[-1]
    assert isinstance(done, Done)
    assert (done.answer, done.model, done.fallback) == ("groq answer", "groq:some-model", True)


def test_sticky_survives_a_third_round_too(tmp_path):
    class GroqTwoSearches(FakeGroq):
        async def stream(self, system, turns, tools_enabled):
            step = sum(1 for t in turns if t.role == "model")
            self.calls.append(step)
            if step < 2 and tools_enabled:
                yield ToolCalls([FunctionCall("web_search", {"query": f"q{step}"}, None)])
            else:
                yield TextDelta("final")
            yield StepEnd(model="groq:some-model")

    gemini, groq = FakeGemini(), GroqTwoSearches()
    events = run(run_chat(agent_for(FallbackLLM(gemini, groq), tmp_path), "A: hard question"))
    assert len(gemini.calls) == 1 and groq.calls == [0, 1, 2]
    assert events[-1].answer == "final" and events[-1].fallback is True


def test_next_user_message_starts_fresh_and_tries_gemini_first(tmp_path):
    gemini, groq = FakeGemini(), FakeGroq()
    agent = agent_for(FallbackLLM(gemini, groq), tmp_path)

    first = run(run_chat(agent, "A: first question"))
    assert first[-1].fallback is True and len(gemini.calls) == 1

    second = run(run_chat(agent, "C: second question"))  # Gemini works for this one
    assert len(gemini.calls) == 2, "second message must try Gemini first again"
    assert gemini.calls[1][0].endswith("C: second question")
    assert second[-1].answer == "gemini answer"
    assert second[-1].model == "gemini-4-hydrogen" and second[-1].fallback is False
    assert len(groq.calls) == 2  # untouched by the second message


def test_gemini_failing_on_step_two_switches_to_groq_for_step_two_only_onwards(tmp_path):
    """Gemini serves step 1 (tool call with its own signature); it 503s on step 2;
    Groq finishes. Nothing foreign was sent to Gemini, and Gemini is not retried."""

    class GeminiThen503(FakeGemini):
        async def stream(self, system, turns, tools_enabled):
            step = sum(1 for t in turns if t.role == "model")
            self.calls.append(step)
            if step == 0:
                yield ToolCalls([FunctionCall("web_search", {"query": "x"}, "g1")])
                yield StepEnd(raw=object(), model="gemini-4-hydrogen")
            else:
                raise gerrors.ServerError(503, {})

    gemini, groq = GeminiThen503(), FakeGroq()
    events = run(run_chat(agent_for(FallbackLLM(gemini, groq), tmp_path), "ask something"))
    assert gemini.calls == [0, 1]
    assert [s for _, s in groq.calls] == [1]
    assert events[-1].answer == "groq answer" and events[-1].fallback is True


def test_two_concurrent_requests_do_not_share_sticky_state(tmp_path):
    """Request A falls back (Gemini 503). While A is paused after falling back,
    request B runs its second step; B must still be served by Gemini."""
    a_fell_back = asyncio.Event()
    b_may_continue = asyncio.Event()

    async def b_waits_for_a_fallback():  # B's step 2 only starts once A is on Groq
        await asyncio.wait_for(a_fell_back.wait(), 2)

    async def a_signals_then_waits():  # A's Groq step 1 -> signal, let B run
        a_fell_back.set()
        await asyncio.sleep(0.05)

    async def a_step2_waits_for_b():
        await asyncio.wait_for(b_may_continue.wait(), 2)

    gemini = FakeGemini(hooks={("B: question", 1): b_waits_for_a_fallback})
    groq = FakeGroq(hooks={("A: question", 0): a_signals_then_waits, ("A: question", 1): a_step2_waits_for_b})
    llm = FallbackLLM(gemini, groq)

    async def scenario():
        a = Agent(llm, WebSearch(Provider()), Memory(tmp_path / "a.db"))
        b = Agent(llm, WebSearch(Provider()), Memory(tmp_path / "b.db"))

        async def run_b():
            events = await run_chat(b, "B: question")
            b_may_continue.set()
            return events

        return await asyncio.gather(run_chat(a, "A: question"), run_b())

    a_events, b_events = run(scenario())

    # A: fell back at step 1 and stayed on Groq for step 2
    assert a_events[-1].fallback is True and a_events[-1].model == "groq:some-model"
    assert [s for q, s in groq.calls if q.endswith("A: question")] == [0, 1]
    # B: both of its steps were served by Gemini even though A was on Groq at the same time
    b_gemini_steps = [s for q, s in gemini.calls if q.endswith("B: question")]
    assert b_gemini_steps == [0, 1]
    assert b_events[-1].model == "gemini-4-hydrogen" and b_events[-1].fallback is False
    assert not [c for c in groq.calls if c[0].endswith("B: question")]
    # and Gemini was never asked to continue A's request
    assert [s for q, s in gemini.calls if q.endswith("A: question")] == [0]


def test_no_shared_state_is_kept_on_the_llm_object():
    llm = FallbackLLM(FakeGemini(), FakeGroq())
    assert not hasattr(llm, "last_used")
    assert set(vars(llm)) == {"primary", "fallback", "event_timeout"}


def test_groq_failing_on_a_sticky_step_is_raised_and_gemini_is_not_retried(tmp_path):
    from app.groq_llm import GroqError

    class GroqBreaksOnStep2(FakeGroq):
        async def stream(self, system, turns, tools_enabled):
            step = sum(1 for t in turns if t.role == "model")
            self.calls.append(step)
            if step == 0:
                yield ToolCalls([FunctionCall("web_search", {"query": "g"}, None)])
                yield StepEnd(model="groq:some-model")
            else:
                raise GroqError(429, "rate limit")

    gemini = FakeGemini()
    agent = agent_for(FallbackLLM(gemini, GroqBreaksOnStep2()), tmp_path)
    with pytest.raises(GroqError):
        run(run_chat(agent, "A: question"))
    assert len(gemini.calls) == 1  # no switching back to Gemini


def test_without_the_fix_the_live_failure_would_happen(tmp_path):
    """Guard for the fake itself: a non-sticky wrapper reproduces the live 400."""

    class NonSticky(FallbackLLM):
        async def stream(self, system, turns, tools_enabled):
            sticky_off = [t for t in turns]
            for t in sticky_off:
                if t.role == "model":
                    object.__setattr__(t, "fallback", False)  # pretend we don't know
            async for ev in super().stream(system, turns, tools_enabled):
                yield ev

    gemini, groq = FakeGemini(), FakeGroq()
    agent = agent_for(NonSticky(gemini, groq), tmp_path)
    with pytest.raises(gerrors.ClientError) as info:
        run(run_chat(agent, "A: what is the latest python?"))
    assert info.value.code == 400 and "thought_signature" in str(info.value)
