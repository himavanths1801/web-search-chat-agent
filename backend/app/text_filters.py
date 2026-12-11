"""Filters applied to the model's streamed text before the user sees it.

Both are streaming-safe: they work on chunks of any size and hold back only as
much text as is needed to decide whether it is something to remove.
"""
from __future__ import annotations

import re


class PrefixStripper:
    """Safety net: drops a leading [YYYY-MM-DD HH:MM TZ] if the model writes one
    despite the instructions. Streams through untouched in the normal case."""

    _PREFIX = re.compile(r"^\s*\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}[^\]\n]{0,12}\]\s*")
    _MAX_HOLD = 40

    def __init__(self):
        self._buf = ""
        self._started = False

    def feed(self, chunk: str) -> str:
        if self._started:
            return chunk
        self._buf += chunk
        stripped = self._buf.lstrip()
        if not stripped:
            return ""  # only whitespace so far
        if not stripped.startswith("["):
            return self._release(self._buf)
        m = self._PREFIX.match(self._buf)
        if m:
            return self._release(self._buf[m.end():])
        if "]" in self._buf or len(self._buf) > self._MAX_HOLD:
            return self._release(self._buf)  # a bracket, but not a timestamp
        return ""

    def flush(self) -> str:
        return self._release(self._buf) if not self._started else ""

    def _release(self, text: str) -> str:
        self._started = True
        self._buf = ""
        return text


class CitationStripper:
    """Removes citation markers some models invent, such as 【1†Title】 and
    [1†Title] (also [1:2†Title]), including when a marker is split across
    chunks. Real markdown such as [text](url) or [1] is left alone.

    The spaces/tabs just before a marker go with it, so "word 【1†x】." becomes
    "word." Trailing whitespace and any possible start of a marker are held
    back until the next chunk shows what they are (or flush() is called).
    """

    _MARKER = re.compile(r"[ \t]*(?:【[^】\n]{0,200}†[^】\n]{0,200}】|\[\d+(?::\d+)?†[^\]\n]{0,200}\])")
    # A possible marker that has started but is not finished yet, at the very end.
    _PARTIAL = re.compile(r"[ \t]*(?:【[^】\n]{0,200}|\[\d*(?::\d*)?(?:†[^\]\n]{0,200})?)?$")

    def __init__(self):
        self._buf = ""

    def feed(self, chunk: str) -> str:
        self._buf = self._MARKER.sub("", self._buf + chunk)
        m = self._PARTIAL.search(self._buf)
        cut = m.start() if m else len(self._buf)
        out, self._buf = self._buf[:cut], self._buf[cut:]
        return out

    def flush(self) -> str:
        out, self._buf = self._buf, ""
        return out
