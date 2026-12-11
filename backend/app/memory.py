"""Persistent chat memory backed by SQLite.

Every message is stored with a timezone-aware timestamp, kept in UTC in the
database. Callers convert to the display time zone themselves.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

STOP_WORDS = frozenset(
    """a about above after again all also am an and any are aren't as at be because
    been before being below between both but by can can't cannot could did didn't do
    does doesn't doing don't down during each few for from further had has hasn't have
    haven't having he her here hers him his how i i'd i'll i'm i've if in into is isn't
    it it's its just me more most my no nor not of off on once only or other our ours
    out over own same she should so some such than that that's the their theirs them
    then there these they this those through to too under until up us very was wasn't
    we were weren't what what's when where which while who whom why will with won't
    would you you'd you'll you're you've your yours tell please ask asked say said
    know""".split()
)

_WORD = re.compile(r"[a-z0-9][a-z0-9'+#.-]*")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    role      TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content   TEXT NOT NULL,
    timestamp TEXT NOT NULL  -- ISO 8601, always UTC
)
"""


# A user message is "unanswered" when the message right after it is not an
# assistant message (the reply failed or never finished). Such questions stay
# in the history but are kept out of the model's context.
_UNANSWERED = """(m.role = 'user' AND COALESCE(
    (SELECT n.role FROM messages n
      WHERE n.id = (SELECT MIN(id) FROM messages WHERE id > m.id)), '') <> 'assistant')"""


@dataclass(frozen=True)
class Message:
    id: int
    role: str
    content: str
    timestamp: datetime  # timezone-aware, UTC


def keywords(text: str) -> set[str]:
    """Lowercased words with stop words and punctuation-only tokens removed."""
    words = (w.strip(".-'") for w in _WORD.findall(text.lower()))
    return {w for w in words if w and w not in STOP_WORDS}


class Memory:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        conn = self._connect()
        try:
            with conn:
                conn.execute(_SCHEMA)
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        # One short-lived connection per call keeps this safe across threads.
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row(row: sqlite3.Row) -> Message:
        return Message(
            id=row["id"],
            role=row["role"],
            content=row["content"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
        )

    def add(self, role: str, content: str, timestamp: datetime | None = None) -> Message:
        """Store a message. `timestamp` must be timezone-aware; default is now (UTC)."""
        if role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', got {role!r}")
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        ts = timestamp.astimezone(timezone.utc)
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    "INSERT INTO messages (role, content, timestamp) VALUES (?, ?, ?)",
                    (role, content, ts.isoformat()),
                )
            msg_id = cur.lastrowid
        finally:
            conn.close()
        return Message(id=msg_id, role=role, content=content, timestamp=ts)

    def recent(self, n: int, answered_only: bool = False) -> list[Message]:
        """The last `n` messages, oldest first. With `answered_only`, questions
        that never got a reply are left out (use this for the model's context)."""
        if n <= 0:
            return []
        where = f"WHERE NOT {_UNANSWERED}" if answered_only else ""
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM messages m {where} ORDER BY m.id DESC LIMIT ?", (n,)
            ).fetchall()
        finally:
            conn.close()
        return [self._row(r) for r in reversed(rows)]

    def unanswered_ids(self) -> set[int]:
        """Ids of user messages that have no reply."""
        conn = self._connect()
        try:
            rows = conn.execute(f"SELECT m.id FROM messages m WHERE {_UNANSWERED}").fetchall()
        finally:
            conn.close()
        return {r["id"] for r in rows}

    def recall(
        self,
        query: str,
        before_id: int | None = None,
        k: int = 5,
        answered_only: bool = False,
    ) -> list[Message]:
        """Older messages that share keywords with `query`.

        Only messages with id < before_id are considered (pass the id of the
        oldest message already in the prompt so nothing is repeated). Score is
        the number of shared keywords; ties go to the more recent message.
        Messages with no overlap are never returned. Result is oldest first.
        With `answered_only`, questions that never got a reply are skipped.
        """
        q = keywords(query)
        if not q or k <= 0:
            return []
        conn = self._connect()
        try:
            conds, args = [], []
            if before_id is not None:
                conds.append("m.id < ?")
                args.append(before_id)
            if answered_only:
                conds.append(f"NOT {_UNANSWERED}")
            where = f"WHERE {' AND '.join(conds)}" if conds else ""
            rows = conn.execute(f"SELECT * FROM messages m {where}", args).fetchall()
        finally:
            conn.close()
        scored = []
        for r in rows:
            score = len(q & keywords(r["content"]))
            if score:
                scored.append((score, r["id"], r))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        top = sorted(scored[:k], key=lambda t: t[1])
        return [self._row(r) for _, _, r in top]

    def all(self) -> list[Message]:
        """Every message, oldest first."""
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM messages ORDER BY id").fetchall()
        finally:
            conn.close()
        return [self._row(r) for r in rows]

    def clear(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM messages")
        finally:
            conn.close()
