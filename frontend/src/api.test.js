import test from "node:test";
import assert from "node:assert/strict";
import { streamChat, MESSAGES } from "./api.js";

const enc = new TextEncoder();
const wire = (event, data) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

// A fake fetch whose body arrives in the given chunks (strings or raw bytes).
function fakeFetch(chunks, init = {}) {
  return async () =>
    new Response(
      new ReadableStream({
        start(controller) {
          for (const c of chunks) controller.enqueue(typeof c === "string" ? enc.encode(c) : c);
          controller.close();
        },
      }),
      { status: 200, headers: { "content-type": "text/event-stream" }, ...init },
    );
}

function recorder() {
  const calls = [];
  const h = {};
  for (const name of ["onSearching", "onSources", "onToken", "onDone", "onError"]) {
    h[name] = (arg) => calls.push([name, arg]);
  }
  return { calls, h };
}

test("dispatches events in order to the right handlers", async () => {
  const { calls, h } = recorder();
  const body =
    wire("searching", { query: "py" }) +
    wire("sources", { sources: [{ title: "T", url: "https://x.com" }] }) +
    wire("token", { text: "Hel" }) +
    wire("token", { text: "lo" }) +
    wire("done", { model: "m", fallback: true });
  await streamChat("hi", h, { fetchImpl: fakeFetch([body]) });
  assert.deepEqual(calls, [
    ["onSearching", "py"],
    ["onSources", [{ title: "T", url: "https://x.com" }]],
    ["onToken", "Hel"],
    ["onToken", "lo"],
    ["onDone", { model: "m", fallback: true }],
  ]);
});

test("events split across network chunks, and a multi-byte character split mid-byte", async () => {
  const { calls, h } = recorder();
  const bytes = enc.encode(wire("token", { text: "✓ done" }) + wire("done", { model: "m" }));
  const cut = bytes.indexOf(0xe2) + 1; // inside the 3-byte "✓"
  await streamChat("hi", h, {
    fetchImpl: fakeFetch([bytes.slice(0, cut), bytes.slice(cut, cut + 9), bytes.slice(cut + 9)]),
  });
  assert.deepEqual(calls, [
    ["onToken", "✓ done"],
    ["onDone", { model: "m" }],
  ]);
});

test("an error event reaches onError once with the server's friendly message", async () => {
  const { calls, h } = recorder();
  const msg = "The AI service is busy right now. Please try again in a moment.";
  await streamChat("hi", h, { fetchImpl: fakeFetch([wire("error", { message: msg, code: "rate_limited" })]) });
  assert.deepEqual(calls, [["onError", msg]]);
});

test("a stream that ends without done or error is reported as interrupted", async () => {
  const { calls, h } = recorder();
  await streamChat("hi", h, { fetchImpl: fakeFetch([wire("token", { text: "Half" })]) });
  assert.deepEqual(calls, [["onToken", "Half"], ["onError", MESSAGES.interrupted]]);
});

test("a network failure gives a friendly message, not the raw error", async () => {
  const { calls, h } = recorder();
  await streamChat("hi", h, {
    fetchImpl: async () => {
      throw new TypeError("fetch failed: ECONNREFUSED 127.0.0.1:8000");
    },
  });
  assert.deepEqual(calls, [["onError", MESSAGES.network]]);
});

test("a 422 uses the server's {error} text", async () => {
  const { calls, h } = recorder();
  const fetchImpl = async () =>
    new Response(JSON.stringify({ error: "Please type a message (1 to 4000 characters)." }), { status: 422 });
  await streamChat("", h, { fetchImpl });
  assert.deepEqual(calls, [["onError", "Please type a message (1 to 4000 characters)."]]);
});

test("a non-JSON server error falls back to the generic message", async () => {
  const { calls, h } = recorder();
  await streamChat("hi", h, { fetchImpl: async () => new Response("<html>502</html>", { status: 502 }) });
  assert.deepEqual(calls, [["onError", MESSAGES.generic]]);
});

test("sends a POST with the message as JSON", async () => {
  let seen;
  await streamChat("hello", recorder().h, {
    fetchImpl: async (url, init) => {
      seen = { url, init };
      return fakeFetch([wire("done", { model: "m" })])();
    },
  });
  assert.equal(seen.url, "/api/chat");
  assert.equal(seen.init.method, "POST");
  assert.deepEqual(JSON.parse(seen.init.body), { message: "hello" });
});
