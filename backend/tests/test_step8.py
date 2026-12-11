"""Step 8: final round without tools, honest empty-answer fallback, prompt rules,
failed questions kept out of context, citation markers, search backends."""
import asyncio
import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from google.genai import errors as gerrors

from app.agent import FALLBACK_ANSWER, FINAL_ROUND_NOTE, SYSTEM_PROMPT, Agent, Done, Token, sources_answer
from app.llm import FunctionCall, StepEnd, TextDelta, ToolCalls
from app.memory import Memory
from app.text_filters import CitationStripper
from app.tools.providers import (
    DuckDuckGoProvider,
    SearchResult,
    TavilyProvider,
    make_provider,
)
from app.tools.web_search import WebSearch

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)


def run(coro):
    return asyncio.run(coro)


def collect(agen):
    async def go():
        return [e async for e in agen]

    return run(go())


class ScriptedLLM:
    def __init__(self, steps):
        self.steps, self.calls = list(steps), []

    async def stream(self, system, turns, tools_enabled):
        self.calls.append((system, list(turns), tools_enabled))
        for ev in self.steps[len(self.calls) - 1]:
            yield ev
        yield StepEnd(model="fake")


class Provider:
    name = "fake"

    async def search(self, query, recency, max_results):
        return [SearchResult(f"Weather in {query}", f"https://example.com/{query}", "s")]


def call(q):
    return FunctionCall("web_search", {"query": q}, None)


def make_agent(tmp_path, steps):
    memory = Memory(tmp_path / "m.db")
    llm = ScriptedLLM(steps)
    return Agent(llm, WebSearch(Provider()), memory, now=lambda: NOW), llm, memory


# ===== 1. final round: no tools, instruction, honest fallback =================

def test_final_round_gets_the_answer_now_instruction_and_earlier_rounds_do_not(tmp_path):
    agent, llm, _ = make_agent(tmp_path, [
        [ToolCalls([call("bangalore"), call("delhi")])],   # round 1: two parallel calls
        [ToolCalls([call("delhi weather")])],              # round 2
        [TextDelta("Here is what I found.")],              # round 3: tools off
    ])
    events = collect(agent.chat("compare the current weather in Bangalore and Delhi"))

    assert [c[2] for c in llm.calls] == [True, True, False]
    assert FINAL_ROUND_NOTE not in llm.calls[0][0] and FINAL_ROUND_NOTE not in llm.calls[1][0]
    final_system = llm.calls[2][0]
    assert final_system.endswith(FINAL_ROUND_NOTE)
    assert "you cannot search any more" in final_system
    assert "using only what the searches above returned" in final_system
    assert "Say clearly what you could not confirm" in final_system
    assert events[-1].answer == "Here is what I found."


def test_empty_final_round_with_sources_gives_honest_source_list(tmp_path):
    """The live failure: searches ran, the tools-off round returned no text."""
    agent, llm, memory = make_agent(tmp_path, [
        [ToolCalls([call("bangalore"), call("delhi")])],
        [ToolCalls([call("more")])],
        [],  # nothing from the model
    ])
    events = collect(agent.chat("compare the current weather in Bangalore and Delhi"))
    answer = events[-1].answer
    assert answer != FALLBACK_ANSWER
    assert "couldn't turn the results into a reliable answer" in answer
    assert "can't confirm the details" in answer
    assert "- [Weather in bangalore](https://example.com/bangalore)" in answer
    assert "- [Weather in delhi](https://example.com/delhi)" in answer
    # it is streamed to the user and stored like any answer
    assert "".join(e.text for e in events if isinstance(e, Token)) == answer
    assert memory.all()[-1].content == answer


def test_empty_answer_with_no_sources_keeps_the_generic_message(tmp_path):
    agent, _, _ = make_agent(tmp_path, [[]])
    assert collect(agent.chat("hello"))[-1].answer == FALLBACK_ANSWER


def test_model_silent_after_a_search_round_also_gets_the_source_list(tmp_path):
    agent, _, _ = make_agent(tmp_path, [[ToolCalls([call("x")])], []])  # round 2: no calls, no text
    assert collect(agent.chat("q"))[-1].answer.startswith("I searched, but")


def test_sources_answer_lists_at_most_five_and_escapes_brackets():
    srcs = [SearchResult(f"T{i} [draft]", f"https://e.com/{i}", "") for i in range(8)]
    text = sources_answer(srcs)
    assert text.count("\n- [") == 5
    assert "[T0 (draft)](https://e.com/0)" in text and "T5" not in text
    assert sources_answer([]) == FALLBACK_ANSWER


# ===== 2 & 7. prompt rules ====================================================

@pytest.mark.parametrize("phrase", [
    "Search only when needed",
    "one web_search call per distinct subject",
    "in the same step so they run in parallel",
    "at most two search rounds",
    "If the results do not contain the data asked for",
    "say so plainly, then give what the sources do say",
    "Never invent the missing numbers",
    "Keep answers short by default",
    "a few sentences or a short list",
    "Do not output raw HTML tags",
    "Do not write citation markers",
    "[YYYY-MM-DD HH:MM TZ]",
])
def test_system_prompt_contains_the_rules(phrase):
    assert phrase in SYSTEM_PROMPT


# ===== 4. failed questions stay visible but are not model context =============

def test_memory_unanswered_questions_are_excluded_only_when_asked(tmp_path):
    m = Memory(tmp_path / "m.db")
    m.add("user", "answered question about pineapples", NOW - timedelta(hours=5))
    m.add("assistant", "pineapple answer", NOW - timedelta(hours=5))
    failed = m.add("user", "failed question about pineapples", NOW - timedelta(hours=4))
    m.add("user", "next question", NOW - timedelta(hours=3))
    m.add("assistant", "next answer", NOW - timedelta(hours=3))
    last = m.add("user", "still waiting", NOW - timedelta(hours=1))

    assert [x.content for x in m.all()][2] == "failed question about pineapples"      # stays visible
    assert m.unanswered_ids() == {failed.id, last.id}
    assert [x.content for x in m.recent(10, answered_only=True)] == [
        "answered question about pineapples", "pineapple answer", "next question", "next answer"]
    assert len(m.recent(10)) == 6                                                      # default unchanged
    hits = m.recall("pineapple pineapples", k=5, answered_only=True)
    assert [h.content for h in hits] == ["answered question about pineapples", "pineapple answer"]
    assert failed.id in [h.id for h in m.recall("pineapple pineapples", k=5)]                    # default unchanged


def test_failed_question_is_not_sent_to_the_model_or_merged_into_the_next_one(tmp_path):
    memory = Memory(tmp_path / "m.db")

    class Boom:
        async def stream(self, system, turns, tools_enabled):
            raise gerrors.ServerError(503, {})
            yield

    first = Agent(Boom(), WebSearch(Provider()), memory, now=lambda: NOW)
    with pytest.raises(gerrors.ServerError):
        collect(first.chat("what is the weather in delhi?"))
    assert [m.content for m in memory.all()] == ["what is the weather in delhi?"]  # still in history

    llm = ScriptedLLM([[TextDelta("ok")]])
    second = Agent(llm, WebSearch(Provider()), memory, now=lambda: NOW + timedelta(minutes=5))
    collect(second.chat("explain hash maps"))

    system, turns, _ = llm.calls[0]
    assert len(turns) == 1 and turns[0].role == "user"
    assert "explain hash maps" in turns[0].text
    assert "delhi" not in turns[0].text and "delhi" not in system   # not context, not recalled
    assert [m.content for m in memory.all()][0] == "what is the weather in delhi?"  # still visible


def test_history_api_marks_unanswered_questions(tmp_path):
    from fastapi.testclient import TestClient

    from app.api import Services
    from app.main import create_app

    memory = Memory(tmp_path / "m.db")
    memory.add("user", "failed one", NOW)
    memory.add("user", "good one", NOW + timedelta(minutes=1))
    memory.add("assistant", "good answer", NOW + timedelta(minutes=1))
    client = TestClient(create_app(Services(memory=memory, tz="Asia/Kolkata")))
    msgs = client.get("/api/history").json()["messages"]
    assert [(m["content"], m["answered"]) for m in msgs] == [
        ("failed one", False), ("good one", True), ("good answer", True)]


# ===== 5. citation markers ====================================================

def stream_through(chunks):
    f = CitationStripper()
    return "".join(f.feed(c) for c in chunks) + f.flush()


@pytest.mark.parametrize("text,expected", [
    ("See the docs 【1†Python docs】 for details.", "See the docs for details."),
    ("Delhi is 24°C [1†AccuWeather] today.", "Delhi is 24°C today."),
    ("Two [1†A][2†B] markers.", "Two markers."),
    ("Ref 【4:0†source】.", "Ref."),
    ("Ref [3:1†Title here].", "Ref."),
    ("No markers here.", "No markers here."),
    ("A [link](https://x.com), a footnote [1], and 【重要】 stay.", "A [link](https://x.com), a footnote [1], and 【重要】 stay."),
    ("Array a[0] and b[i†] and [x†y]", "Array a[0] and b[i†] and [x†y]"),
])
def test_citation_markers_are_removed_and_real_text_kept(text, expected):
    assert stream_through([text]) == expected


@pytest.mark.parametrize("text", [
    "Weather is mild 【1†Times of India】. Rain later [2†IMD Delhi] too, and [link](http://a.b) stays.",
    "x 【12:3†Some Long Title With Spaces - Site】 y [4†Another one] z",
])
def test_markers_split_at_every_possible_chunk_boundary(text):
    whole = stream_through([text])
    assert "†" not in whole
    for i in range(1, len(text)):
        assert stream_through([text[:i], text[i:]]) == whole, f"split at {i}"
    for size in (1, 2, 3, 7):  # fixed-size chunks, down to one character at a time
        assert stream_through([text[i:i + size] for i in range(0, len(text), size)]) == whole


def test_unterminated_marker_and_long_brackets_are_not_swallowed_forever():
    assert stream_through(["end of text [1†never closed"]) == "end of text [1†never closed"
    long_text = "【" + "x" * 300 + "】 tail"
    assert stream_through([long_text[:100], long_text[100:]]) == long_text


def test_text_streams_promptly_when_no_marker_is_pending():
    f = CitationStripper()
    assert f.feed("Hello wor") == "Hello wor"
    assert f.feed("ld. ") == "ld."          # only the trailing space is held back
    assert f.feed("Next") == " Next"


def test_agent_never_streams_or_stores_citation_markers(tmp_path):
    chunks = ["Delhi is warm ", "【1†Times", " of India】", ". Bangalore is mild [2", "†IMD]", " per sources."]
    agent, llm, memory = make_agent(tmp_path, [[TextDelta(c) for c in chunks]])
    events = collect(agent.chat("weather?"))
    streamed = "".join(e.text for e in events if isinstance(e, Token))
    assert streamed == "Delhi is warm. Bangalore is mild per sources."
    assert "†" not in streamed and "【" not in streamed
    assert events[-1].answer == streamed
    assert memory.all()[-1].content == streamed


# ===== 3. defaults and .env.example ==========================================

def test_default_gemini_model_and_env_example_docs(monkeypatch):
    import dotenv

    from app import config

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert importlib.reload(config).GEMINI_MODEL == "gemini-3.5-flash-lite"
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    assert importlib.reload(config).GEMINI_MODEL == "gemini-3.8-flash"  # still overridable
    monkeypatch.undo()
    importlib.reload(config)

    example = (Path(__file__).resolve().parents[2] / ".env.example").read_text()
    assert "default gemini-3.5-flash-lite" in example
    assert "gemini-3.8-flash" in example and "gemini-4-hydrogen" in example
    assert "free-tier availability varies" in example.lower() and "503" in example and "429" in example


# ===== 8. DuckDuckGo backends / timeout ======================================

class FakeDDGS:
    created = []
    calls = []
    error = None

    def __init__(self, timeout=None):
        FakeDDGS.created.append(timeout)

    def text(self, query, **kw):
        FakeDDGS.calls.append(kw)
        if FakeDDGS.error:
            raise FakeDDGS.error
        return [{"title": "T", "href": "https://t.com", "body": "b"}]


@pytest.fixture
def fake_ddgs(monkeypatch):
    import ddgs

    FakeDDGS.created, FakeDDGS.calls, FakeDDGS.error = [], [], None
    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    return FakeDDGS


def test_ddg_uses_two_fast_backends_and_a_five_second_engine_timeout_by_default(fake_ddgs):
    provider = make_provider("")  # no Tavily key
    assert isinstance(provider, DuckDuckGoProvider)
    run(provider.search("q", None, 5))
    assert fake_ddgs.created == [5]
    assert fake_ddgs.calls[0]["backend"] == "duckduckgo,brave"
    assert fake_ddgs.calls[0]["backend"] != "auto"


def test_ddg_backend_and_timeout_are_configurable(fake_ddgs):
    run(make_provider("", ddg_timeout=3, ddg_backend="mojeek").search("q", "day", 5))
    assert fake_ddgs.created == [3]
    assert fake_ddgs.calls[0]["backend"] == "mojeek" and fake_ddgs.calls[0]["timelimit"] == "d"


def test_tavily_is_still_preferred_when_its_key_is_set():
    assert isinstance(make_provider("FAKE-TAVILY-KEY", ddg_backend="mojeek"), TavilyProvider)


def test_ddg_total_time_stays_inside_the_tool_timeout():
    from app.tools import web_search

    assert 5 < web_search.TIMEOUT_SECONDS  # per-engine timeout is below the overall cap
    assert DuckDuckGoProvider()._timeout < web_search.TIMEOUT_SECONDS


def test_ddg_no_results_is_an_empty_result_not_a_failure(fake_ddgs):
    from ddgs.exceptions import DDGSException

    fake_ddgs.error = DDGSException("No results found.")
    resp = run(WebSearch(DuckDuckGoProvider()).search("zzzz"))
    assert resp.ok and resp.text.startswith('No results found for "zzzz"')


def test_ddg_real_errors_still_become_tool_text_errors(fake_ddgs):
    from ddgs.exceptions import DDGSException

    fake_ddgs.error = DDGSException("Error in engine brave: blocked")
    resp = run(WebSearch(DuckDuckGoProvider()).search("q"))
    assert not resp.ok and resp.text.startswith("Error: Search failed (duckduckgo, DDGSException")


def test_ddg_env_settings(monkeypatch):
    import dotenv

    from app import config

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    for v in ("DDG_BACKEND", "DDG_TIMEOUT"):
        monkeypatch.delenv(v, raising=False)
    c = importlib.reload(config)
    assert (c.DDG_BACKEND, c.DDG_TIMEOUT) == ("duckduckgo,brave", 5.0)
    monkeypatch.setenv("DDG_BACKEND", "bing")
    monkeypatch.setenv("DDG_TIMEOUT", "3")
    c = importlib.reload(config)
    assert (c.DDG_BACKEND, c.DDG_TIMEOUT) == ("bing", 3.0)
    monkeypatch.undo()
    importlib.reload(config)


# ===== alternate spelling retry and temperature units ==========================

def test_prompt_tells_model_to_retry_with_alternate_spelling_and_use_celsius(tmp_path):
    for phrase in ("retry once with an alternate spelling", "Bengaluru for Bangalore",
                   "Celsius for places in India"):
        assert phrase in SYSTEM_PROMPT
    # the rule reaches the model on every round, and a retry with another spelling works
    class EmptyThenFound(Provider):
        async def search(self, query, recency, max_results):
            return [] if query == "Bangalore weather" else await super().search(query, recency, max_results)

    memory = Memory(tmp_path / "m.db")
    llm = ScriptedLLM([
        [ToolCalls([call("Bangalore weather")])],
        [ToolCalls([call("Bengaluru weather")])],
        [TextDelta("Bengaluru is mild.")],
    ])
    agent = Agent(llm, WebSearch(EmptyThenFound()), memory, now=lambda: NOW)
    events = collect(agent.chat("weather in Bangalore"))
    assert all("retry once with an alternate spelling" in c[0] for c in llm.calls)
    assert [c[2] for c in llm.calls] == [True, True, False]
    assert "no results found" in llm.calls[1][1][-1].results[0].text.lower()
    assert events[-1].answer == "Bengaluru is mild."
