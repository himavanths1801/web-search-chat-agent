import json

import pytest
from fastapi.testclient import TestClient

from app import config
from app.api import Services
from app.main import create_app
from app.memory import Memory


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    import app.fake_mode as fm

    async def no_wait(*a, **k):
        return None

    monkeypatch.setattr(fm.asyncio, "sleep", no_wait)  # keep tests fast
    return TestClient(create_app(Services(memory=Memory(tmp_path / "m.db"))))


def events(client, message):
    with client.stream("POST", "/api/chat", json={"message": message}) as r:
        body = "".join(r.iter_text())
    out = []
    for block in body.strip().split("\n\n"):
        e, d = block.split("\n")
        out.append((e[7:], json.loads(d[6:])))
    return out


def test_health_reports_fake_mode(client):
    assert client.get("/health").json() == {"status": "ok", "mode": "fake"}


def test_plain_reply_is_labelled_demo_and_uses_demo_model(client):
    evs = events(client, "Explain a hash map")
    assert evs[-1] == ("done", {"model": "fake-demo"})
    text = "".join(d["text"] for e, d in evs if e == "token")
    assert "Demo mode" in text and "Explain a hash map" in text


def test_search_trigger_runs_fake_search_with_demo_sources(client):
    evs = events(client, "What is the latest Python?")
    assert [e for e, _ in evs][:2] == ["searching", "sources"]
    import re

    assert all(re.match(r"https://(\w+\.)?example\.com/demo-\d", s["url"]) for s in evs[1][1]["sources"])
    assert "Demo mode" in "".join(d["text"] for e, d in evs if e == "token")


def test_fallback_trigger_sets_fallback_flag(client):
    assert events(client, "show the fallback notice")[-1] == (
        "done", {"model": "groq:fake-backup", "fallback": True})


def test_error_trigger_gives_friendly_error(client):
    evs = events(client, "please error")
    assert evs[-1][0] == "error" and evs[-1][1]["code"] == "unavailable"


def test_table_trigger_streams_a_table_with_citation_markers_removed(client):
    evs = events(client, "show a table please")
    text = "".join(d["text"] for e, d in evs if e == "token")
    assert "| City | Conditions | Note |" in text and "|---|---|---|" in text
    assert "†" not in text and "【" not in text and "[2" not in text
    assert evs[-1] == ("done", {"model": "fake-demo"})
