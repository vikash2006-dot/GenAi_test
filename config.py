"""
Central settings for the AeroVantage X9 RAG assistant.

Every value can be overridden in the `.env` file (see .env.example) or as an
environment variable. No API key is ever hard-coded here.

Providers
---------
* LLM_PROVIDER       = gemini | ollama
* EMBEDDING_PROVIDER = gemini | local
If you leave them empty: when GEMINI_API_KEY is set, Gemini is used for both;
otherwise the project runs fully offline (Ollama chat model + Chroma's built-in
local MiniLM embedding model).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    return value or default


# --- Secrets ---------------------------------------------------------------
GEMINI_API_KEY = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")

# --- Providers -------------------------------------------------------------
_default_provider = "gemini" if GEMINI_API_KEY else ""
LLM_PROVIDER = _env("LLM_PROVIDER", _default_provider or "ollama").lower()
EMBEDDING_PROVIDER = _env("EMBEDDING_PROVIDER", _default_provider or "local").lower()

GEMINI_CHAT_MODEL = _env("GEMINI_CHAT_MODEL", _env("MODEL_NAME", "gemini-2.5-flash"))
GEMINI_EMBEDDING_MODEL = _env("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
OLLAMA_CHAT_MODEL = _env("OLLAMA_CHAT_MODEL", "llama3.2")
OLLAMA_BASE_URL = _env("OLLAMA_BASE_URL", "http://localhost:11434")

# --- Data & storage --------------------------------------------------------
PDF_PATH = Path(_env("PDF_PATH", str(BASE_DIR / "data" / "aerovantage_x9_drone_manual_50p.pdf")))
CHROMA_DIR = Path(_env("CHROMA_DIR", str(BASE_DIR / "chroma_db")))
# One collection per embedding provider: vectors from different models must never mix.
COLLECTION_NAME = f"aerovantage_x9_{EMBEDDING_PROVIDER}"

# --- Chunking --------------------------------------------------------------
CHUNK_SIZE = int(_env("CHUNK_SIZE", "700"))        # characters
CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "120"))  # characters

# --- Retrieval -------------------------------------------------------------
TOP_K = int(_env("TOP_K", "5"))              # chunks handed to the LLM
CANDIDATES_K = int(_env("CANDIDATES_K", "10"))  # per retriever before fusion

NOT_FOUND = "[not found]"


def validate() -> None:
    """Fail early with a clear message instead of a stack trace."""
    if LLM_PROVIDER not in {"gemini", "ollama"}:
        raise SystemExit(f"LLM_PROVIDER must be 'gemini' or 'ollama', got {LLM_PROVIDER!r}")
    if EMBEDDING_PROVIDER not in {"gemini", "local"}:
        raise SystemExit(f"EMBEDDING_PROVIDER must be 'gemini' or 'local', got {EMBEDDING_PROVIDER!r}")
    if "gemini" in (LLM_PROVIDER, EMBEDDING_PROVIDER) and not GEMINI_API_KEY:
        raise SystemExit(
            "Gemini is selected but GEMINI_API_KEY is missing.\n"
            "Run `python main.py setup` to add your key, or put it in the .env file."
        )
