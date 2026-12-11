"""Settings read from environment variables (.env at the repo root)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
AGENT_TZ = os.getenv("AGENT_TZ", "Asia/Kolkata")
# Model is configurable so a retired model can be swapped without code changes.
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
# Gemini 3+/4 only (Gemini 2.x uses thinking_budget=0 instead): minimal|low|medium|high|xhigh
GEMINI_THINKING_LEVEL = (os.getenv("GEMINI_THINKING_LEVEL") or "low").lower()

# Optional fallback LLM. Used only when Gemini fails with a 429, a 5xx or a timeout.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# PLACEHOLDER DEFAULT: not verified against Groq's current model list (the docs were
# unreachable when this was written). Check console.groq.com/docs/models for a
# tool-calling model and set GROQ_MODEL if this ID is retired.
GROQ_MODEL = os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile"

# SQLite file holding the chat memory (gitignored). Defaults to backend/memory.db.
# Demo mode for trying the UI without API keys: scripted model, canned search results.
FAKE_LLM = os.getenv("FAKE_LLM", "").lower() in ("1", "true", "yes")

MEMORY_DB_PATH = os.getenv("MEMORY_DB_PATH") or str(
    Path(__file__).resolve().parents[1] / ("memory.fake.db" if FAKE_LLM else "memory.db")
)

# DuckDuckGo fallback search (ddgs). "auto" tries every engine in turn, starting with
# Wikipedia, which is slow; two general web engines in parallel are faster.
# ddgs engine names: duckduckgo, brave, mojeek, startpage, yahoo, wikipedia, grokipedia.
DDG_BACKEND = os.getenv("DDG_BACKEND") or "duckduckgo,brave"
DDG_TIMEOUT = float(os.getenv("DDG_TIMEOUT") or 5)  # seconds per engine request
