import { useEffect, useRef, useState } from "react";

export default function Composer({ disabled, onSend }) {
  const [text, setText] = useState("");
  const ref = useRef(null);
  const wasDisabled = useRef(false);

  // Grow with the content, up to a limit.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [text]);

  // Give focus back when a reply finishes.
  useEffect(() => {
    if (wasDisabled.current && !disabled) ref.current?.focus();
    wasDisabled.current = disabled;
  }, [disabled]);

  const submit = () => {
    const value = text.trim();
    if (!value || disabled) return;
    setText("");
    onSend(value);
  };

  const onKeyDown = (e) => {
    // Enter sends; Shift+Enter inserts a newline; ignore Enter while composing (IME).
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <textarea
        ref={ref}
        value={text}
        rows={1}
        maxLength={4000}
        disabled={disabled}
        placeholder={disabled ? "Waiting for the reply…" : "Ask anything… (Shift+Enter for a new line)"}
        aria-label="Message"
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKeyDown}
      />
      <button type="submit" disabled={disabled || !text.trim()} aria-label="Send">
        Send
      </button>
    </form>
  );
}
