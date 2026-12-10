import test from "node:test";
import assert from "node:assert/strict";
import { createSseParser, parseData } from "./sse.js";

const wire = (event, data) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

test("parses a single complete event", () => {
  const p = createSseParser();
  assert.deepEqual(p.feed(wire("token", { text: "Hi" })), [
    { event: "token", data: '{"text":"Hi"}' },
  ]);
});

test("several events in one chunk come out in order", () => {
  const p = createSseParser();
  const chunk =
    wire("searching", { query: "python" }) + wire("token", { text: "a" }) + wire("done", { model: "m" });
  const evs = p.feed(chunk);
  assert.deepEqual(evs.map((e) => e.event), ["searching", "token", "done"]);
  assert.deepEqual(parseData(evs[0]), { query: "python" });
  assert.deepEqual(parseData(evs[2]), { model: "m" });
});

test("an event split across chunks waits until complete", () => {
  const p = createSseParser();
  assert.deepEqual(p.feed("event: tok"), []);
  assert.deepEqual(p.feed('en\ndata: {"text": "He'), []);
  assert.deepEqual(p.feed('llo"}\n'), []); // only one newline so far
  const evs = p.feed("\n");
  assert.equal(evs.length, 1);
  assert.deepEqual(parseData(evs[0]), { text: "Hello" });
});

test("every possible split point of two events gives the same result", () => {
  const full = wire("token", { text: "héllo wörld ✓" }) + wire("done", { model: "x", fallback: true });
  const expected = createSseParser().feed(full);
  assert.equal(expected.length, 2);
  for (let i = 1; i < full.length; i++) {
    const p = createSseParser();
    const got = [...p.feed(full.slice(0, i)), ...p.feed(full.slice(i))];
    assert.deepEqual(got, expected, `split at ${i}`);
  }
});

test("one character at a time", () => {
  const full = wire("searching", { query: "q" }) + wire("token", { text: "x" });
  const p = createSseParser();
  const got = [];
  for (const ch of full) got.push(...p.feed(ch));
  assert.deepEqual(got.map((e) => e.event), ["searching", "token"]);
});

test("CRLF line endings, including a CRLF split between chunks", () => {
  const p = createSseParser();
  assert.deepEqual(p.feed('event: token\r\ndata: {"text":"a"}\r'), []);
  const evs = p.feed("\n\r\n");
  assert.equal(evs.length, 1);
  assert.deepEqual(parseData(evs[0]), { text: "a" });
});

test("comments and unknown fields are ignored; data without a space is accepted", () => {
  const p = createSseParser();
  const evs = p.feed(': keep-alive\n\nid: 7\nevent: token\ndata:{"text":"z"}\n\n');
  assert.equal(evs.length, 1);
  assert.equal(evs[0].event, "token");
  assert.deepEqual(parseData(evs[0]), { text: "z" });
});

test("multi-line data is joined with a newline; default event name is message", () => {
  const p = createSseParser();
  const [ev] = p.feed("data: line one\ndata: line two\n\n");
  assert.deepEqual(ev, { event: "message", data: "line one\nline two" });
});

test("an incomplete trailing event is held back, not emitted", () => {
  const p = createSseParser();
  const evs = p.feed(wire("token", { text: "a" }) + 'event: token\ndata: {"text": "b"}');
  assert.equal(evs.length, 1);
  assert.deepEqual(parseData(evs[0]), { text: "a" });
});

test("parseData returns null for invalid JSON", () => {
  assert.equal(parseData({ event: "token", data: "{not json" }), null);
});
