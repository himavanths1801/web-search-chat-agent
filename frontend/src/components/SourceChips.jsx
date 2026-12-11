import { chipLabel } from "../labels.js";

// Only http(s) links become clickable chips.
const isWeb = (url) => /^https?:\/\//i.test(url);

export default function SourceChips({ sources }) {
  const list = sources.filter((s) => isWeb(s.url));
  if (!list.length) return null;
  return (
    <ul className="sources" aria-label="Sources">
      {list.map((s) => {
        const { title, host } = chipLabel(s);
        return (
          <li key={s.url}>
            <a
              className="chip"
              href={s.url}
              target="_blank"
              rel="noopener noreferrer"
              title={`${s.title || host} — ${host}`}
            >
              {/* title and hostname are separate lines; if only the site name is left, show just the host */}
              <span className="chip-title">{title || host}</span>
              {title && <span className="chip-host">{host}</span>}
            </a>
          </li>
        );
      })}
    </ul>
  );
}
