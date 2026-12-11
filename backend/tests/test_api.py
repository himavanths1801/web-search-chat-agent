import json
import logging

import pytest
from fastapi.testclient import TestClient
from google.genai import errors as gerrors

from app.api import Services
from app.fallback_llm import FallbackLLM
from app.llm import FunctionCall, StepEnd, TextDelta, ToolCalls
from app.main import create_app
from app.memory import Memory
from app.tools.providers import SearchResult
from app.tools.web_search import WebSearch

SECRET = "AIzaSyFAKE-SECRET-KEY-1234"


# ---- test doubles ------------------------------------------------------------

class ScriptedLLM:
    """Test double: each script entry is the event list of one model step."""

    def __init__(self, steps, model="fake-model"):
        self.steps, self.model, self.n = list(steps), model, 0

    async def stream(self, system, turns, tools_enabled):
        step = self.steps[self.n]
        self.n += 1
        for ev in step:
            yield ev
        yield StepEnd(model=self.model)


class RaisingLLM:
    def __init__(self, exc):
        self.exc = exc

    async def stream(self, system, turns, tools_enabled):
        raise self.exc
        yield  # pragma: no cover


class FakeProvider:
    name = "fake"

    async def search(self, query, recency, max_results):
        return [
            SearchResult("Python Release", "https://python.org/downloads", "Python 3.14 is out."),
            SearchResult("PEP 745", "https://peps.python.org/pep-0745/", "Release schedule."),
        ]


def make_client(tmp_path, llm):
    services = Services(llm=llm, search=WebSearch(FakeProvider()),
                        memory=Memory(tmp_path / "m.db"), tz="Asia/Kolkata")
    return TestClient(create_app(services)), services


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        assert lines[0].startswith("event: ") and lines[1].startswith("data: "), block
        events.append((lines[0][7:], json.loads(lines[1][6:])))
    return events


def chat(client, message="hello"):
    with client.stream("POST", "/api/chat", json={"message": message}) as r:
        body = "".join(r.iter_text())
        return r, parse_sse(body), body


# ---- chat stream ---------------------------------------------------------------

def test_stream_without_search(tmp_path):
    client, _ = make_client(tmp_path, ScriptedLLM([[TextDelta("A hash map "), TextDelta("maps keys.")]]))
    r, events, _ = chat(client, "Explain a hash map")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    assert [e for e, _ in events] == ["token", "token", "done"]
    assert "".join(d["text"] for e, d in events if e == "token") == "A hash map maps keys."
    assert events[-1] == ("done", {"model": "fake-model"})


def test_stream_with_search_emits_searching_sources_tokens_done(tmp_path):
    llm = ScriptedLLM([
        [ToolCalls([FunctionCall("web_search", {"query": "latest python version"}, None)])],
        [TextDelta("Python 3.14 "), TextDelta("(python.org).")],
    ])
    client, _ = make_client(tmp_path, llm)
    _, events, _ = chat(client, "What is the latest Python version?")
    assert [e for e, _ in events] == ["searching", "sources", "token", "token", "done"]
    assert events[0][1] == {"query": "latest python version"}
    assert events[1][1] == {"sources": [
        {"title": "Python Release", "url": "https://python.org/downloads"},
        {"title": "PEP 745", "url": "https://peps.python.org/pep-0745/"},
    ]}
    assert events[-1] == ("done", {"model": "fake-model"})  # no "fallback" key when not used


def test_done_reports_fallback_model_when_gemini_is_rate_limited(tmp_path):
    primary = RaisingLLM(gerrors.APIError(429, {"error": {"message": "quota"}}))
    groq = ScriptedLLM([[TextDelta("Answer from the fallback.")]], model="groq:some-model")
    client, _ = make_client(tmp_path, FallbackLLM(primary, groq))
    _, events, _ = chat(client)
    assert events[-1] == ("done", {"model": "groq:some-model", "fallback": True})
    assert events[0] == ("token", {"text": "Answer from the fallback."})


def test_answer_and_question_are_saved_with_timestamps(tmp_path):
    client, services = make_client(tmp_path, ScriptedLLM([[TextDelta("Hi there.")]]))
    chat(client, "hello")
    msgs = services.memory.all()
    assert [(m.role, m.content) for m in msgs] == [("user", "hello"), ("assistant", "Hi there.")]


# ---- errors ---------------------------------------------------------------------

@pytest.mark.parametrize("exc,code", [
    (gerrors.APIError(429, {"error": {"message": f"quota for key {SECRET}"}}), "rate_limited"),
    (gerrors.ServerError(503, {"error": {"message": SECRET}}), "unavailable"),
    (gerrors.ClientError(404, {"error": {"message": f"model gemini-bogus not found {SECRET}"}}), "bad_request"),
    (gerrors.ClientError(400, {"error": {"message": SECRET}}), "bad_request"),
    (gerrors.ClientError(403, {"error": {"message": SECRET}}), "auth"),
    (TimeoutError(SECRET), "timeout"),
    (RuntimeError(f"boom {SECRET}"), "internal"),
])
def test_errors_are_friendly_and_leak_nothing(tmp_path, caplog, exc, code):
    client, _ = make_client(tmp_path, RaisingLLM(exc))
    with caplog.at_level(logging.ERROR, logger="app.api"):
        r, events, body = chat(client)
    assert r.status_code == 200  # the stream itself opened fine
    assert [e for e, _ in events] == ["error"]
    data = events[0][1]
    assert data["code"] == code and data["message"].endswith((".", ")"))
    for leaked in (SECRET, "Traceback", "File \"", "gemini-bogus", "RuntimeError", "APIError"):
        assert leaked not in body
    # details are logged server-side
    assert "chat request failed" in caplog.text
    assert any(rec.exc_info for rec in caplog.records)


def test_client_errors_from_gemini_do_not_fall_back_and_surface_as_error_event(tmp_path):
    primary = RaisingLLM(gerrors.ClientError(404, {"error": {"message": "bad model"}}))
    groq = ScriptedLLM([[TextDelta("must not be used")]], model="groq:x")
    client, _ = make_client(tmp_path, FallbackLLM(primary, groq))
    _, events, _ = chat(client)
    assert [(e, d["code"]) for e, d in events] == [("error", "bad_request")]
    assert groq.n == 0


def test_error_after_partial_answer_still_ends_with_error_event(tmp_path):
    class Partial:
        async def stream(self, system, turns, tools_enabled):
            yield TextDelta("Half an ans")
            raise gerrors.ServerError(500, {})

    client, _ = make_client(tmp_path, Partial())
    _, events, _ = chat(client)
    assert [e for e, _ in events] == ["token", "error"]


def test_missing_gemini_key_is_reported_as_config_error(tmp_path, monkeypatch):
    from app import config

    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    services = Services(search=WebSearch(FakeProvider()), memory=Memory(tmp_path / "m.db"))
    client = TestClient(create_app(services))
    _, events, body = chat(client)
    assert events[0][0] == "error" and events[0][1]["code"] == "config"
    assert "GEMINI_API_KEY" in events[0][1]["message"]  # names the variable, not a value


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "   "}, {"message": "x" * 4001}, {"msg": "hi"}])
def test_invalid_message_gets_friendly_422(tmp_path, payload):
    client, _ = make_client(tmp_path, ScriptedLLM([[TextDelta("x")]]))
    r = client.post("/api/chat", json=payload)
    assert r.status_code == 422
    assert r.json() == {"error": "Please type a message (1 to 4000 characters)."}


# ---- history ----------------------------------------------------------------------

def test_history_lists_messages_with_utc_and_local_timestamps_then_clears(tmp_path):
    client, services = make_client(tmp_path, ScriptedLLM([[TextDelta("Sure.")]]))
    assert client.get("/api/history").json() == {"timezone": "Asia/Kolkata", "messages": []}

    chat(client, "What time is it?")
    data = client.get("/api/history").json()
    assert data["timezone"] == "Asia/Kolkata"
    user, assistant = data["messages"]
    assert (user["role"], user["content"]) == ("user", "What time is it?")
    assert (assistant["role"], assistant["content"]) == ("assistant", "Sure.")
    assert user["timestamp"].endswith("+00:00")  # stored and sent as UTC
    assert user["local_time"].endswith("IST")
    assert user["id"] < assistant["id"]

    r = client.delete("/api/history")
    assert r.status_code == 200 and r.json() == {"cleared": 2}
    assert client.get("/api/history").json()["messages"] == []
    assert services.memory.all() == []


def test_history_survives_a_new_app_instance(tmp_path):
    client, _ = make_client(tmp_path, ScriptedLLM([[TextDelta("Noted.")]]))
    chat(client, "remember pineapple")
    # new app + new Services on the same database file == server restart
    client2, _ = make_client(tmp_path, ScriptedLLM([[TextDelta("x")]]))
    contents = [m["content"] for m in client2.get("/api/history").json()["messages"]]
    assert contents == ["remember pineapple", "Noted."]


def test_health_still_works_and_default_app_has_no_side_effects():
    from app.main import app

    assert TestClient(app).get("/health").json() == {"status": "ok"}
