// Clean labels for source chips: the page title (shortened) on one line, the
// hostname on its own line. Search results often end the title with the site
// name or even the domain ("Delhi weather - Times of India", "... | example.com",
// "Delhi weatherwww.example.com"); that repeats what the hostname line already says.

export const MAX_TITLE_CHARS = 56;

export function hostnameOf(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return String(url);
  }
}

const norm = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
const SEPARATOR = /\s+[|\-–—·•]\s+/;
const DOMAIN_LIKE = /^(?:https?:\/\/)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?:\/\S*)?$/i;

// Does this trailing piece just name the site the link points to?
function isSiteName(segment, host) {
  const s = segment.trim();
  if (!s) return false;
  if (DOMAIN_LIKE.test(s)) return true;
  const n = norm(s);
  const labels = host.split(".").slice(0, -1).filter((l) => l.length > 2).map(norm); // drop the TLD
  return labels.some((l) => n === l || (l.length > 4 && n.includes(l)));
}

export function shorten(text, max = MAX_TITLE_CHARS) {
  if (text.length <= max) return text;
  const cut = text.slice(0, max);
  const at = cut.lastIndexOf(" ");
  return (at > max * 0.6 ? cut.slice(0, at) : cut).replace(/[\s,;:.\-–—|]+$/, "") + "…";
}

export function cleanTitle(title, url) {
  const host = hostnameOf(url);
  let t = (title || "").replace(/\s+/g, " ").trim();

  // Hostname glued or appended to the very end, with no separator.
  const escaped = host.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  t = t.replace(new RegExp(`\\s*(?:https?:\\/\\/)?(?:www\\.)?${escaped}\\/?$`, "i"), "");
  t = t.replace(/[\s|\-–—·•]+$/, "").trim(); // a separator left dangling by the removal

  // Trailing " - Site name" / " | domain.com" segments (at most two).
  for (let i = 0; i < 2; i++) {
    const parts = t.split(SEPARATOR);
    if (parts.length > 1 && isSiteName(parts[parts.length - 1], host)) {
      t = parts.slice(0, -1).join(" - ").trim();
    } else break;
  }
  if (t && isSiteName(t, host) && DOMAIN_LIKE.test(t)) return ""; // the title was only a domain
  return shorten(t);
}

// { title, host }. `title` is "" when nothing but the site name was left.
export function chipLabel(source) {
  return { title: cleanTitle(source.title, source.url), host: hostnameOf(source.url) };
}
