import { createSseParser, parseData } from "./sse.js";

export const MESSAGES = {
  network: "Couldn't reach the server. Check that the back end is running and try again.",
  interrupted: "The connection was interrupted before the answer finished. Please try again.",
  generic: "Something went wrong. Please try again.",
};

// Send a message and stream the reply. Calls handlers.onSearching(query),
// onSources(list), onToken(text), onDone(info), onError(message) as events
// arrive. onError is called at most once, and never with raw error details.
export async function streamChat(message, handlers, { signal, fetchImpl = fetch } = {}) {
  let res;
  try {
    res = await fetchImpl("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ message }),
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") return;
    handlers.onError?.(MESSAGES.network);
    return;
  }

  if (!res.ok) {
    let text = MESSAGES.generic;
    try {
      const body = await res.json();
      if (typeof body?.error === "string") text = body.error;
    } catch {
      /* keep the generic message */
    }
    handlers.onError?.(text);
    return;
  }

  const parser = createSseParser();
  const decoder = new TextDecoder();
  const reader = res.body.getReader();
  let finished = false;

  const dispatch = (ev) => {
    const data = parseData(ev);
    if (data === null) return;
    switch (ev.event) {
      case "searching":
        handlers.onSearching?.(String(data.query ?? ""));
        break;
      case "sources":
        handlers.onSources?.(Array.isArray(data.sources) ? data.sources : []);
        break;
      case "token":
        if (typeof data.text === "string") handlers.onToken?.(data.text);
        break;
      case "done":
        finished = true;
        handlers.onDone?.(data);
        break;
      case "error":
        finished = true;
        handlers.onError?.(typeof data.message === "string" ? data.message : MESSAGES.generic);
        break;
      default:
        break;
    }
  };

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const ev of parser.feed(decoder.decode(value, { stream: true }))) dispatch(ev);
    }
  } catch (err) {
    if (err?.name === "AbortError") return;
    if (!finished) handlers.onError?.(MESSAGES.interrupted);
    return;
  }
  if (!finished) handlers.onError?.(MESSAGES.interrupted);
}

export async function fetchHistory() {
  const res = await fetch("/api/history");
  if (!res.ok) throw new Error(`history ${res.status}`);
  return res.json(); // { timezone, messages: [{ id, role, content, timestamp, local_time }] }
}

export async function clearHistory() {
  const res = await fetch("/api/history", { method: "DELETE" });
  if (!res.ok) throw new Error(`clear ${res.status}`);
  return res.json();
}
