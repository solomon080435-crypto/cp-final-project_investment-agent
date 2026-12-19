import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = DATA_DIR / "chroma"
SOURCES_DIR = DATA_DIR / "sources"
COLLECTION_NAME = "investment_sources"

EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
LLM_MODEL = os.getenv(
    "NVIDIA_LLM_MODEL",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
)


def finnhub_api_key() -> str:
    return os.getenv("FINNHUB_API_KEY", "").strip()


def minimum_relevance() -> float:
    value = float(os.getenv("RAG_MIN_RELEVANCE", "0.35"))
    if not 0 <= value <= 1:
        raise ValueError("RAG_MIN_RELEVANCE must be between 0 and 1.")
    return value


def knowledge_cutoff():
    """Reference date for quiz-mode leak warnings. Default: release date of
    the default model (its real training cutoff is earlier, so this warns
    on the safe side)."""
    from datetime import date

    return date.fromisoformat(os.getenv("LLM_KNOWLEDGE_CUTOFF", "2026-04-28"))


def analysis_max_tokens() -> int:
    """Output budget for the final analysis (reasoning + answer)."""
    value = int(os.getenv("LLM_MAX_TOKENS", "6000"))
    if value < 500:
        raise ValueError("LLM_MAX_TOKENS must be at least 500.")
    return value


def analysis_thinking_enabled() -> bool:
    """LLM_THINKING=off (default since 2026-12-13): 2-14x faster and stable in
    the benchmark (docs/thinking_benchmark.md). on: the model reasons first,
    is sometimes more careful, but can run out of budget. Per request the
    default can be overridden (CLI --thinking, web page checkbox)."""
    value = os.getenv("LLM_THINKING", "off").strip().casefold()
    if value not in {"on", "off"}:
        raise ValueError("LLM_THINKING must be 'on' or 'off'.")
    return value == "on"


def helper_max_tokens() -> int:
    """Output budget for small JSON tasks (alias extraction, routing)."""
    value = int(os.getenv("LLM_HELPER_MAX_TOKENS", "800"))
    if value < 100:
        raise ValueError("LLM_HELPER_MAX_TOKENS must be at least 100.")
    return value


def max_evidence_age_days() -> int:
    value = int(os.getenv("RAG_MAX_AGE_DAYS", "3"))
    if value < 0:
        raise ValueError("RAG_MAX_AGE_DAYS cannot be negative.")
    return value
