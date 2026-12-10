// Incremental Server-Sent Events parser. POST + streaming means we cannot use
// EventSource, so we read the fetch body ourselves and feed text chunks here.
//
// feed(chunk) returns the events completed by that chunk, [{ event, data }].
// Chunks may split an event anywhere (even between "\r" and "\n"); several
// events may arrive in one chunk. Incomplete trailing events are held back.

export function createSseParser() {
  let buffer = "";

  function parseBlock(block) {
    let event = "message";
    const data = [];
    for (const line of block.split("\n")) {
      if (line === "" || line.startsWith(":")) continue; // blank or comment
      const i = line.indexOf(":");
      const field = i === -1 ? line : line.slice(0, i);
      let value = i === -1 ? "" : line.slice(i + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "event") event = value;
      else if (field === "data") data.push(value);
    }
    return data.length ? { event, data: data.join("\n") } : null;
  }

  return {
    feed(chunk) {
      buffer += chunk;
      // A trailing "\r" might be the first half of "\r\n": hold it back.
      const held = buffer.endsWith("\r") ? "\r" : "";
      const text = (held ? buffer.slice(0, -1) : buffer).replace(/\r\n|\r/g, "\n");
      const parts = text.split("\n\n");
      buffer = parts.pop() + held;
      const events = [];
      for (const part of parts) {
        const ev = parseBlock(part);
        if (ev) events.push(ev);
      }
      return events;
    },
  };
}

// JSON payload of an event, or null if it is not valid JSON.
export function parseData(ev) {
  try {
    return JSON.parse(ev.data);
  } catch {
    return null;
  }
}
