function hostname(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

// Only http(s) links become clickable chips.
const isWeb = (url) => /^https?:\/\//i.test(url);

export default function SourceChips({ sources }) {
  const list = sources.filter((s) => isWeb(s.url));
  if (!list.length) return null;
  return (
    <ul className="sources" aria-label="Sources">
      {list.map((s) => (
        <li key={s.url}>
          <a className="chip" href={s.url} target="_blank" rel="noopener noreferrer" title={s.title || s.url}>
            <span className="chip-title">{s.title || hostname(s.url)}</span>
            <span className="chip-host">{hostname(s.url)}</span>
          </a>
        </li>
      ))}
    </ul>
  );
}
