"""Settings read from environment variables (.env at the repo root)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
AGENT_TZ = os.getenv("AGENT_TZ", "Asia/Kolkata")
# Model is configurable so a retired model can be swapped without code changes.
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
