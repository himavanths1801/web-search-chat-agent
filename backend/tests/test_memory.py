from datetime import datetime, timedelta, timezone

import pytest

from app.memory import Memory, keywords

IST = timezone(timedelta(hours=5, minutes=30))


@pytest.fixture
def mem(tmp_path):
    return Memory(tmp_path / "memory.db")


def test_timestamp_is_stored_and_normalised_to_utc(mem):
    # 18:30 IST on 1 Mar is 13:00 UTC
    when = datetime(2026, 3, 1, 18, 30, tzinfo=IST)
    mem.add("user", "hello", when)

    (msg,) = mem.all()
    assert msg.timestamp == when  # same instant
    assert msg.timestamp.utcoffset() == timedelta(0)  # returned in UTC
    assert msg.timestamp.hour == 13 and msg.timestamp.minute == 0


def test_raw_database_value_is_utc_iso(mem):
    mem.add("user", "hi", datetime(2026, 3, 1, 18, 30, tzinfo=IST))
    import sqlite3

    raw = sqlite3.connect(mem.db_path).execute("SELECT timestamp FROM messages").fetchone()[0]
    assert raw == "2026-03-01T13:00:00+00:00"


def test_default_timestamp_is_now_in_utc(mem):
    before = datetime.now(timezone.utc)
    msg = mem.add("user", "hi")
    assert before <= msg.timestamp <= datetime.now(timezone.utc)
    assert msg.timestamp.utcoffset() == timedelta(0)


def test_naive_timestamp_rejected(mem):
    with pytest.raises(ValueError):
        mem.add("user", "hi", datetime(2026, 3, 1, 12, 0))


def test_invalid_role_rejected(mem):
    with pytest.raises(ValueError):
        mem.add("system", "hi")


def test_recent_returns_last_n_oldest_first(mem):
    for i in range(10):
        mem.add("user" if i % 2 == 0 else "assistant", f"message {i}")

    got = mem.recent(3)
    assert [m.content for m in got] == ["message 7", "message 8", "message 9"]
    assert [m.role for m in got] == ["assistant", "user", "assistant"]


def test_recent_with_fewer_messages_than_n_and_empty(mem):
    assert mem.recent(20) == []
    mem.add("user", "only one")
    assert [m.content for m in mem.recent(20)] == ["only one"]
    assert mem.recent(0) == []


def test_recall_finds_old_message_by_keyword(mem):
    mem.add("user", "My favourite programming language is Haskell")
    mem.add("assistant", "Nice choice, Haskell is purely functional.")
    for i in range(30):
        mem.add("user", f"unrelated chatter number {i}")
    last_recent_start = mem.recent(20)[0].id

    hits = mem.recall("what was that language I liked, Haskell?", before_id=last_recent_start)

    contents = [m.content for m in hits]
    assert "My favourite programming language is Haskell" in contents
    assert all(m.id < last_recent_start for m in hits)


def test_recall_ignores_stop_words_and_no_overlap(mem):
    mem.add("user", "the cat is on the mat")
    # only stop words in common -> nothing returned
    assert mem.recall("what is the of and to") == []
    assert mem.recall("quantum chromodynamics") == []


def test_recall_respects_before_id_and_k_and_ranks_by_overlap(mem):
    a = mem.add("user", "python web framework fastapi")
    b = mem.add("user", "python only")
    c = mem.add("user", "python fastapi uvicorn deployment")
    d = mem.add("user", "python fastapi newest")

    hits = mem.recall("python fastapi deployment", before_id=d.id, k=2)
    # d excluded by before_id; c (3 shared) and a (2 shared) beat b (1)
    assert [m.id for m in hits] == [a.id, c.id]
    assert b.id not in [m.id for m in hits]


def test_stop_word_list_is_clean():
    from app.memory import STOP_WORDS

    assert all(w.isascii() and '"' not in w and "(" not in w for w in STOP_WORDS)
    assert {"the", "is", "know", "what"} <= STOP_WORDS


def test_keywords_removes_stop_words_and_punctuation():
    assert keywords("What is the latest Python version?") == {"latest", "python", "version"}
    assert keywords("C++ and C# are fine") == {"c++", "c#", "fine"}


def test_persistence_across_restarts(tmp_path):
    db = tmp_path / "memory.db"
    first = Memory(db)
    when = datetime(2026, 5, 4, 9, 15, tzinfo=timezone.utc)
    first.add("user", "remember the code word: pineapple", when)
    first.add("assistant", "Noted.")
    del first  # simulate the server process ending

    second = Memory(db)  # new process, same file
    msgs = second.all()
    assert [m.content for m in msgs] == ["remember the code word: pineapple", "Noted."]
    assert msgs[0].timestamp == when
    assert second.recall("pineapple")[0].content.startswith("remember")


def test_clear_empties_history(mem):
    mem.add("user", "a")
    mem.add("assistant", "b")
    mem.clear()
    assert mem.all() == []
    assert mem.recent(5) == []
