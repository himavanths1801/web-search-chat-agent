import { useCallback, useEffect, useRef, useState } from "react";
import { clearHistory, fetchHistory, streamChat } from "./api.js";
import Composer from "./components/Composer.jsx";
import HistoryPanel from "./components/HistoryPanel.jsx";
import Message from "./components/Message.jsx";

const SUGGESTIONS = [
  "Explain how a hash map works",
  "What is the latest stable Python version?",
  "What did I ask you first today?",
];

let nextKey = 0;
const newKey = () => `m${nextKey++}`;

export default function App() {
  const [messages, setMessages] = useState([]);
  const [history, setHistory] = useState(null);
  const [historyError, setHistoryError] = useState(false);
  const [loading, setLoading] = useState(true);
  const [streaming, setStreaming] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const scroller = useRef(null);
  const stickToBottom = useRef(true);
  const abortRef = useRef(null);

  // The side panel always reflects the server's history (with local_time).
  const refreshHistory = useCallback(async () => {
    try {
      const data = await fetchHistory();
      setHistory(data);
      setHistoryError(false);
      return data;
    } catch {
      setHistoryError(true);
      return null;
    }
  }, []);

  // On load, restore the conversation from the server so a refresh keeps it.
  useEffect(() => {
    (async () => {
      const data = await refreshHistory();
      if (data) {
        setMessages(
          data.messages.map((m) => ({ key: `h${m.id}`, role: m.role, content: m.content, sources: [] })),
        );
      }
      setLoading(false);
    })();
    return () => abortRef.current?.abort();
  }, [refreshHistory]);

  // Auto-scroll while text streams, unless the user scrolled up to read.
  useEffect(() => {
    const el = scroller.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [messages, loading]);

  const onScroll = () => {
    const el = scroller.current;
    if (el) stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  const updateLast = (fn) =>
    setMessages((prev) => {
      const copy = prev.slice();
      copy[copy.length - 1] = fn(copy[copy.length - 1]);
      return copy;
    });

  const send = async (text) => {
    if (streaming) return;
    stickToBottom.current = true;
    setStreaming(true);
    setMessages((prev) => [
      ...prev,
      { key: newKey(), role: "user", content: text },
      { key: newKey(), role: "assistant", content: "", sources: [], streaming: true },
    ]);
    const controller = new AbortController();
    abortRef.current = controller;

    await streamChat(
      text,
      {
        onSearching: (query) => updateLast((m) => ({ ...m, searching: query })),
        onSources: (list) =>
          updateLast((m) => {
            const known = new Set(m.sources.map((s) => s.url));
            return { ...m, searching: null, sources: [...m.sources, ...list.filter((s) => !known.has(s.url))] };
          }),
        onToken: (t) => updateLast((m) => ({ ...m, searching: null, content: m.content + t })),
        onDone: (info) =>
          updateLast((m) => ({
            ...m,
            searching: null,
            streaming: false,
            model: info.model,
            fallback: info.fallback === true,
          })),
        onError: (message) => updateLast((m) => ({ ...m, searching: null, streaming: false, error: message })),
      },
      { signal: controller.signal },
    );

    updateLast((m) => (m.streaming ? { ...m, streaming: false, searching: null } : m));
    setStreaming(false);
    refreshHistory(); // includes questions whose reply failed
  };

  const onClear = async () => {
    if (!window.confirm("Clear the whole chat history? This can't be undone.")) return;
    try {
      await clearHistory();
      setMessages([]);
      await refreshHistory();
    } catch {
      window.alert("Couldn't clear the history. Please try again.");
    }
  };

  const empty = !loading && messages.length === 0;

  return (
    <div className="app">
      <header className="top">
        <h1>Web Search Chat</h1>
        <div className="top-actions">
          <button className="btn history-toggle" onClick={() => setPanelOpen(true)}>
            History{history?.messages?.length ? ` (${history.messages.filter((m) => m.role === "user").length})` : ""}
          </button>
          <button className="btn danger" onClick={onClear} disabled={streaming || (messages.length === 0 && !history?.messages?.length)}>
            Clear history
          </button>
        </div>
      </header>

      <div className="body">
        <main className="chat">
          <div className="scroll" ref={scroller} onScroll={onScroll} role="log" aria-live="polite" aria-label="Conversation">
            <div className="thread">
              {loading && <p className="muted center">Loading…</p>}
              {historyError && !loading && messages.length === 0 && (
                <p className="muted center">Couldn’t reach the server. Check that the back end is running.</p>
              )}
              {empty && !historyError && (
                <div className="empty">
                  <h2>What would you like to know?</h2>
                  <p className="muted">
                    I answer from my own knowledge, and search the web for things that change, like news,
                    prices and “latest” versions.
                  </p>
                  <div className="suggestions">
                    {SUGGESTIONS.map((s) => (
                      <button key={s} className="btn" onClick={() => send(s)} disabled={streaming}>
                        {s}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {messages.map((m) => (
                <Message key={m.key} msg={m} />
              ))}
            </div>
          </div>
          <Composer disabled={streaming} onSend={send} />
        </main>

        <HistoryPanel open={panelOpen} onClose={() => setPanelOpen(false)} history={history} error={historyError} />
      </div>
    </div>
  );
}
