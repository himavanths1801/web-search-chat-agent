export default function HistoryPanel({ open, onClose, history, error }) {
  const questions = (history?.messages ?? []).filter((m) => m.role === "user");
  return (
    <>
      <div className={`scrim${open ? " show" : ""}`} onClick={onClose} aria-hidden="true" />
      <aside className={`panel${open ? " open" : ""}`} aria-label="History">
        <div className="panel-head">
          <h2>What you asked</h2>
          <button className="icon-btn panel-close" onClick={onClose} aria-label="Close history">
            ✕
          </button>
        </div>
        {error ? (
          <p className="panel-empty">Couldn’t load history. Is the back end running?</p>
        ) : questions.length === 0 ? (
          <p className="panel-empty">Nothing yet. Your questions and when you asked them will appear here.</p>
        ) : (
          <ol className="history-list">
            {[...questions].reverse().map((m) => (
              <li key={m.id}>
                <time dateTime={m.timestamp}>
                  {m.local_time}
                  {m.answered === false && (
                    <span className="tag" title="This question got no reply, so it is not used as context.">
                      no reply
                    </span>
                  )}
                </time>
                <span className="q">{m.content}</span>
              </li>
            ))}
          </ol>
        )}
        {history?.timezone && <p className="panel-foot">Times shown in {history.timezone}</p>}
      </aside>
    </>
  );
}
