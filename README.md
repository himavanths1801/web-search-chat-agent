# Web Search Chat Agent
<img width="1088" height="836" alt="screenshot" src="https://github.com/user-attachments/assets/f93338ca-c65c-498b-ab8d-744ec7cab60b" />

A chat agent with exactly one tool, `web_search`, and a memory that remembers what you
asked and when. The back end is Python (FastAPI) and streams answers over SSE. The model
is Gemini, with an optional Groq fallback. The front end is React + Vite.

How it works, trade-offs and what was tested are in [design.md](design.md).

## What it does

- Answers stable questions from the model's own knowledge, and searches the web only for
  things that change (news, prices, weather, "latest").
- Streams the answer as it is written, shows a "Searching..." line, and shows the sources
  it used as chips under the answer.
- Remembers every question and answer in a local SQLite file, with UTC timestamps. A
  history panel on the right lists what you asked and when (in your time zone).
- Survives a server restart: ask "what was my second question?" and it answers with the
  question and its time.

## Requirements

- Python 3.11 or newer
- Node.js 18 or newer, with npm (for the front end)
- A free Gemini API key: https://aistudio.google.com/apikey
- Optional: a Tavily key (better search), a Groq key (fallback model)

## Setup

Clone the repo, then create your `.env` from the example and put your keys in it.
`.env` is gitignored; never commit it.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
notepad .env          # set GEMINI_API_KEY (and optionally TAVILY_API_KEY, GROQ_API_KEY)

cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..

cd frontend
npm install
cd ..
```

Things that commonly trip people up on Windows:

- **Run the commands from the repo root** (the folder that contains `README.md`,
  `backend` and `frontend`), exactly as written. `.env` goes in that root folder, not in
  `backend`.
- **Execution policy.** If PowerShell says running scripts is disabled when you run
  `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that
  window first. It only affects that window. (In `cmd.exe`, use `.venv\Scripts\activate.bat`.)
- **Spaces in the folder path.** If your user or project folder name has a space (for
  example `C:\Users\Jane Doe\...`), `cd` into it with quotes: `cd "C:\Users\Jane Doe\web-search-chat-agent"`.
  After that, the relative commands below work as written.
- **`.env` must not become `.env.txt`.** Notepad may add `.txt` when saving. In the save
  dialog choose "All files" and keep the name `.env`. Check with `dir -Force`.
- **`python` not found.** Try `py -3.11 -m venv .venv` instead. Check the version with
  `python --version`; it must be 3.11 or newer.
- **Two terminals.** Each terminal needs its own `cd`. The back end must be started from
  inside `backend` (so that `app.main` is found), and activated in that terminal.

**macOS / Linux**

```bash
cp .env.example .env
nano .env             # set GEMINI_API_KEY (and optionally TAVILY_API_KEY, GROQ_API_KEY)

cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd ..

cd frontend
npm install
cd ..
```

## Run both servers

Use two terminals. The back end listens on port 8000, the front end on port 5173, and
the front end proxies `/api` to the back end.

**Terminal 1, back end (Windows PowerShell)**

```powershell
cd backend
.venv\Scripts\Activate.ps1
uvicorn app.main:app --port 8000
```

**Terminal 1, back end (macOS / Linux)**

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --port 8000
```

**Terminal 2, front end (all systems)**

```bash
cd frontend
npm run dev
```

Open http://localhost:5173 (keep both terminals running; the page needs the back end). If port 8000 or 5173 is already in use, stop whatever uses it, or the page will not work. To check the back end alone, open http://localhost:8000/health.

### Try it without any API keys (demo mode)

Demo mode uses a scripted model and canned search results, so replies are **not real**.
It is only for looking at the UI. It uses its own database file (`backend/memory.fake.db`).

```powershell
cd backend
.venv\Scripts\Activate.ps1
$env:FAKE_LLM = "1"; uvicorn app.main:app --port 8000      # PowerShell
```

```bash
cd backend && source .venv/bin/activate
FAKE_LLM=1 uvicorn app.main:app --port 8000                # macOS / Linux
```

Then start the front end as above. `/health` answers `{"status":"ok","mode":"fake"}` in demo
mode. In PowerShell, run `Remove-Item Env:FAKE_LLM` (or open a new window) to leave demo mode.

## Example questions

- `What is the weather in Bengaluru today?` (searches)
- `Compare the current weather in Bangalore and Delhi in a table` (parallel searches, table)
- `Who won the most recent Formula 1 race?` (searches)
- `Explain how a hash map handles collisions` (answered without searching)
- `What was my second question, and when did I ask it?` (answered from memory)
- `What did I ask you about weather earlier?` (older messages are recalled by keyword)

## Run the tests

None of the tests call a live API; they use fakes.

```bash
# back end (from the repo root; use backend/.venv/Scripts/pytest on Windows)
backend/.venv/bin/pytest -q backend

# front end
cd frontend
npm test
npm run build
```

On Windows PowerShell the back-end command is `backend\.venv\Scripts\pytest -q backend`.

## Environment variables

Set these in `.env` at the repo root (see `.env.example`). Only `GEMINI_API_KEY` is required.

| Variable | Default | What it does |
|---|---|---|
| `GEMINI_API_KEY` | none (required) | Google AI Studio key for the main model. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID. Free-tier availability varies; a model can return 503 or 429. |
| `GEMINI_THINKING_LEVEL` | `low` | Thinking level for Gemini 3+/4 models: `minimal`, `low`, `medium`, `high`, `xhigh`. Lower is faster. A model may reject some levels. |
| `TAVILY_API_KEY` | empty | If set, Tavily is used for search. If empty, DuckDuckGo (`ddgs`) is used. |
| `DDG_BACKEND` | `duckduckgo,brave` | Which `ddgs` engines to use, comma-separated (`duckduckgo`, `brave`, `mojeek`, `startpage`, `yahoo`, `wikipedia`, `grokipedia`, or `auto`). Used only without a Tavily key. |
| `DDG_TIMEOUT` | `5` | Seconds per DuckDuckGo engine request. The whole search is separately capped at 8 s. |
| `GROQ_API_KEY` | empty | If set, enables the Groq fallback. Empty means no fallback. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model ID. Must support tool use. |
| `AGENT_TZ` | `Asia/Kolkata` | Time zone used for "now" in the prompt and for displayed times. Storage is always UTC. |
| `MEMORY_DB_PATH` | `backend/memory.db` | Where the SQLite memory is stored (gitignored). |
| `FAKE_LLM` | empty | `1` turns on demo mode (scripted, not real). |

## API

- `POST /api/chat` with `{"message": "..."}` streams SSE events: `searching`, `sources`,
  `token`, then `done` (with `model`, and `fallback: true` if Groq answered) or `error`.
- `GET /api/history` returns stored messages with UTC and local times.
- `DELETE /api/history` clears the memory.
- `GET /health`

## Project layout

```
backend/app/     agent loop, LLM adapters (Gemini, Groq, fallback), memory, search tool, API
backend/tests/   pytest tests (fakes only)
frontend/src/    React UI
design.md        architecture, decisions, limits, how it was tested
.env.example     every setting, documented
```
