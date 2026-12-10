import Markdown from "./Markdown.jsx";
import SourceChips from "./SourceChips.jsx";

export default function Message({ msg }) {
  if (msg.role === "user") {
    return (
      <div className="row user">
        <div className="bubble">{msg.content}</div>
      </div>
    );
  }

  const waiting = msg.streaming && !msg.content && !msg.searching && !msg.error;
  return (
    <div className="row assistant">
      <div className="answer">
        {msg.content && (
          <div className={`prose${msg.streaming && !msg.searching ? " streaming" : ""}`}>
            <Markdown>{msg.content}</Markdown>
          </div>
        )}
        {msg.searching && (
          <div className="searching" role="status">
            <span className="spinner" aria-hidden="true" />
            Searching: <q>{msg.searching}</q>
          </div>
        )}
        {waiting && (
          <div className="thinking" role="status" aria-label="Thinking">
            <span /><span /><span />
          </div>
        )}
        {msg.error && (
          <div className="error" role="alert">
            <span aria-hidden="true">⚠</span> {msg.error}
          </div>
        )}
        {msg.sources?.length > 0 && <SourceChips sources={msg.sources} />}
        {msg.fallback && (
          <div className="notice" title={msg.model ? `Model: ${msg.model}` : undefined}>
            ⓘ Answered by the backup model
          </div>
        )}
      </div>
    </div>
  );
}
