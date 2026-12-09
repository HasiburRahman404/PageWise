"""Reads settings from .env so every other file uses the same values."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that holds app/, data/, scripts/
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

# Load .env from the project root (does nothing if the file is missing)
load_dotenv(ROOT_DIR / ".env")


def _get_int(name: str, default: int) -> int:
    """Read an int from the environment, or use the default."""
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def _get_float(name: str, default: float) -> float:
    """Read a float from the environment, or use the default."""
    value = os.getenv(name, "").strip()
    return float(value) if value else default


# --- Paths ---
DATA_DIR: Path = ROOT_DIR / "data"
PDF_PATH: Path = DATA_DIR / "Machine_Learning_Essentials.pdf"
MANUAL_DIR: Path = DATA_DIR / "manual"
PROCESSED_DIR: Path = DATA_DIR / "processed"
FIGURES_DIR: Path = DATA_DIR / "figures"
INDEX_DIR: Path = DATA_DIR / "index"

BLOCKS_JSON: Path = PROCESSED_DIR / "blocks.json"
TABLES_JSON: Path = PROCESSED_DIR / "tables.json"
FIGURES_JSON: Path = PROCESSED_DIR / "figures.json"
CHUNKS_JSON: Path = PROCESSED_DIR / "chunks.json"
FORMULAS_JSON: Path = MANUAL_DIR / "formulas.json"
TABLES_FIX_JSON: Path = MANUAL_DIR / "tables_fix.json"
# Figure descriptions (Gemini drafts + my manual fixes). Kept apart from figures.json,
# because figures.json is rebuilt every time we run extract_all.py.
FIGURE_DESCRIPTIONS_JSON: Path = MANUAL_DIR / "figure_descriptions.json"

CHROMA_COLLECTION: str = "ml_essentials"

# --- LLM ---
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_VISION_MODEL: str = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite").strip()
LLM_TIMEOUT_SECONDS: int = _get_int("LLM_TIMEOUT_SECONDS", 30)
LLM_TEMPERATURE: float = _get_float("LLM_TEMPERATURE", 0.0)
# Only for reasoning models (Groq gpt-oss): low | medium | high
LLM_REASONING_EFFORT: str = os.getenv("LLM_REASONING_EFFORT", "medium").strip().lower()

# --- Search ---
VECTOR_TOP_K: int = _get_int("VECTOR_TOP_K", 8)
BM25_TOP_K: int = _get_int("BM25_TOP_K", 8)
FINAL_TOP_K: int = _get_int("FINAL_TOP_K", 6)
MIN_SIMILARITY: float = _get_float("MIN_SIMILARITY", 0.30)

# --- Input limits ---
MAX_QUESTION_CHARS: int = 1000


def has_llm_key() -> bool:
    """Return True if the key for the chosen LLM provider is set."""
    if LLM_PROVIDER == "gemini":
        return bool(GEMINI_API_KEY)
    return bool(GROQ_API_KEY)


def summary() -> dict:
    """Return the main settings (without secret keys) for a quick check."""
    return {
        "pdf_found": PDF_PATH.exists(),
        "llm_provider": LLM_PROVIDER,
        "chat_model": GEMINI_MODEL if LLM_PROVIDER == "gemini" else GROQ_MODEL,
        "llm_key_set": has_llm_key(),
        "vision_model": GEMINI_VISION_MODEL,
        "top_k": (VECTOR_TOP_K, BM25_TOP_K, FINAL_TOP_K),
        "min_similarity": MIN_SIMILARITY,
    }


if __name__ == "__main__":
    # Run: python -m app.config
    for key, value in summary().items():
        print(f"{key:15} {value}")
