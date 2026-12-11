# Design

This document describes how the agent is built, why, and what is and is not known to
work. Where something was not tested, it says so.

## Architecture

```
 Browser (React + Vite, :5173)
   |  POST /api/chat  (SSE back)       GET/DELETE /api/history
   v
 FastAPI (:8000)  api.py
   |
   v
 Agent loop  agent.py  (max 3 rounds)
   |-- Memory (SQLite) ---- recent 20 messages + keyword recall of older ones
   |        injected into the prompt, with a [YYYY-MM-DD HH:MM TZ] prefix on each message
   |-- LLM  (FallbackLLM)
   |      |-- GeminiLLM  (primary)
   |      '-- GroqLLM    (only on 429 / 5xx / timeout, only if GROQ_API_KEY is set)
   '-- web_search tool  (the only tool)
          |-- cache (10 min), 8 s timeout, max 5 results, ~300 char snippets
          '-- provider: Tavily if TAVILY_API_KEY is set, else DuckDuckGo (ddgs)
```

One request: the user message is stored, the prompt is built (system rules, current time,
recalled memory, recent messages), and the loop starts. In rounds 1 and 2 the model may
call `web_search`; several calls in one step run in parallel. Round 3 has no tools at all.
Text is streamed to the browser as it arrives, then the answer is stored.

SSE events: `searching`, `sources`, `token`, then `done` or `error`. Errors sent to the
client are fixed friendly sentences; details go to the server log only.

## Why exactly one tool

The brief asks for one tool. It is also the better design: every extra tool is another
schema the model must read and another way to pick wrongly, and the only thing this agent
cannot know from its own knowledge is current information from the web. The tool takes a
query and an optional recency filter and returns a short list of titles, URLs and snippets.
Failures (timeout, provider error, no results) come back as plain text, never as an
exception, so the model can tell the user what happened.

## Why memory is injected, not a tool

Memory is needed on almost every turn ("what was my second question?", follow-ups). If it
were a tool, the model would spend a round trip deciding to call it, which costs time, and
it could forget to. Injecting the recent messages and a few recalled older ones into the
prompt costs nothing extra per turn, is always there, and keeps the tool set at one.

## How it is fast

- **Streaming.** Tokens go to the browser as they arrive; the user sees text early.
- **Search only when needed.** The system prompt tells the model to answer stable questions
  (concepts, code, history) from its own knowledge. A search adds seconds.
- **Parallel searches.** One call per distinct subject, all in one step, run with
  `asyncio.gather`. A two-city comparison costs about one search, not two.
- **Small results.** At most 5 results with snippets cut to about 300 characters, so the
  model reads less and answers sooner.
- **Cache and timeout.** Identical searches are cached for 10 minutes. Each search is
  capped at 8 seconds.
- **Low thinking level.** Gemini 3+/4 models run at `thinking_level=low` by default
  (older 2.x models use `thinking_budget=0`).
- **Round cap.** At most three rounds: two with tools, one without. The prompt asks for at
  most two search rounds.
- **Limited DuckDuckGo engines.** `ddgs` in its default mode tries many engines in turn
  and was reported at 4-5 s per search. The default is now `duckduckgo,brave`, which run in
  parallel inside one batch, with a 5 s per-engine timeout. See "How it was tested" for
  what is and is not measured.

## How it gets things right

- **Current time in the prompt.** "Today", "this week" and similar are resolved against
  the real time in the configured time zone, not the model's training date.
- **Grounding in results.** When it searched, the prompt tells the model to base the answer
  only on the results, not to add facts from memory, and not to invent numbers the results
  lack.
- **Sources.** The sources used are shown as chips and the model is asked to name them.
  Model-made citation markers such as `【1†Title】` are stripped from the stream.
- **Saying when it is not sure.** The prompt asks for "I'm not sure" over guessing, and for
  a plain statement when a search failed or lacks the data.
- **Retry with another spelling.** If a place name returns no results, the prompt asks for
  one retry with an alternate spelling (for example Bengaluru for Bangalore), and for
  consistent temperature units (Celsius for places in India). This is an instruction to the
  model, covered by a fake-model test of the flow; how often a real model follows it was
  not measured.
- **Failures as text.** Search errors are returned to the model as text so the answer can
  say what went wrong.
- **A final round with no tools.** The last round sends no tool declaration at all, with
  earlier search traffic flattened to plain text and an instruction to answer now and say
  what could not be confirmed. If the model still returns no text, the app lists the
  sources it found with an honest note, instead of a generic error. This came from a real
  failure: an earlier version ended a two-city weather question with no answer.

## How memory works

- Every message is stored in SQLite with a UTC timestamp. Times are shown in `AGENT_TZ`.
- Each message in the prompt is prefixed `[YYYY-MM-DD HH:MM TZ]`, so the model can answer
  "what did I ask and when".
- **Recent window:** the last 20 messages (user and assistant together).
- **Keyword recall:** older messages are scored by word overlap with the new question
  (stop words removed, ties broken by recency) and the best few are added. There is no
  stemming and no embeddings, so "pineapples" does not match "pineapple".
- **Failed questions are excluded.** A question whose reply failed stays visible in the
  history panel with a "no reply" tag, but is not sent to the model, so it is not merged
  into the next question. "Unanswered" is judged by message order: a user message not
  followed by an assistant message.

## Groq fallback and its rules

If `GROQ_API_KEY` is set, a Groq model (default `openai/gpt-oss-120b`) is used when Gemini
fails.

- **Falls back only on** HTTP 429, HTTP 5xx, or a timeout (an HTTP timeout, or no event
  from Gemini within 20 seconds).
- **Only if nothing has been sent yet** for that step. A failure in the middle of a stream
  is not retried.
- **Sticky per request.** Once a request has used Groq, the rest of that request stays on
  Groq. This is derived from the request's own turns, not from shared state. The next user
  message starts on Gemini again. The reason is real: Gemini 3+ requires "thought
  signatures" on its own tool calls, so switching back to Gemini after Groq made a tool
  call produced a 400 in a live test. Tool calls made by the other model are also sent to
  Gemini as plain text for the same reason.
- **A 400 never falls back** (nor 401, 403, 404). Those mean the request or the setup is
  wrong (bad key, wrong model ID, bad payload). Sending the same bad request to another
  provider hides a bug and can send the user's data somewhere for nothing. The user gets a
  clear error instead.
- The `done` event carries `fallback: true`, and the UI shows a notice.

## Trade-offs and known limits

- **Memory recall is keyword-based.** It misses paraphrases and different word forms.
- **Source chips and the backup-model notice are not stored.** After a page refresh the
  text remains but the chips do not, because memory stores text only.
- **Free tiers vary.** Gemini free-tier models can return 503 or 429 at any time.
- **Free search can find nothing.** DuckDuckGo via `ddgs` is unofficial and sometimes
  returns no results for a query. Tavily is better but needs a key.
- **Live data may be missing.** Search snippets often do not contain live figures such as
  current temperature; the agent is told to say so.
- **Mid-stream failures** are not retried on Groq.
- **The "no reply" tag** can briefly show for a question whose answer is still streaming,
  or when requests overlap.
- **Single user.** One shared memory, no accounts or authentication.
- **The fallback model is only a fallback.** Behaviour on Groq has been tested once for a
  single question (below), not extensively.

## How it was tested

**Automated tests (no live APIs; everything uses fakes).**
Last run: 168 backend tests passed (pytest), 26 front-end tests passed (`node --test`), and
the front-end build succeeded. They cover the agent loop, parallel calls, the final round,
memory, recall, failed-question exclusion, the Groq fallback rules including sticky
behaviour and "400 never falls back", the search tool (timeout, cache, caps, errors),
citation stripping across chunk boundaries, the API and SSE format, the source-chip labels,
and the SSE parser. The demo mode was also driven in a headless browser: tables, source
chips and the "no reply" tag rendered correctly. That check used scripted replies, not a
real model.

**Real runs on a Windows machine with real keys** (done by hand by the author):

- Gemini (`gemini-3.5-flash-lite`) answered a search question in about 8 seconds.
- A two-city weather comparison took about 5 seconds. The answer honestly said that no
  results were found for Bangalore, because the free search found nothing for it.
- The Groq fallback (`openai/gpt-oss-120b`) answered a question when Gemini returned 503.
- Memory survived a server restart, and "what was my second question" was answered with
  the question and its time.
- A hash-map question was answered without searching.
- A table question rendered as a proper table.

**Model availability seen during testing.** `gemini-4-hydrogen` and `gemini-3.8-flash`
returned 503. `gemini-4-neon` returned 429 with no free quota. Free-tier availability
varies by model and account and can change. `gemini-3.5-flash-lite` is the default because
it worked.

**Not tested.**

- Tavily was not tested separately for speed or quality.
- The new DuckDuckGo engine settings (`duckduckgo,brave`, 5 s timeout) were not timed
  separately, so the claim that they are faster than `auto` is based on how `ddgs` works,
  not on a measurement. The 4-5 s figure for `auto` was observed in a real run.
- The alternate-spelling retry and Celsius instruction are tested with a fake model only.
- Response times above are single runs, not benchmarks.
