"""Runtime configuration for the multi-modal Corrective RAG agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Support both the project-root .env and the ADK agent-folder CRAG/.env.
# Existing process environment variables take precedence (override=False).
for _env_file in (PROJECT_ROOT / ".env", PROJECT_ROOT / "CRAG" / ".env"):
    if _env_file.is_file():
        load_dotenv(_env_file, override=False)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


@dataclass(frozen=True)
class Settings:
    """All tunables, populated from environment variables."""

    # Generation / query rewriting model (ADK model string or LiteLLM route).
    # Provider-style names like "openai/gpt-4o" are resolved through LiteLlm.
    model: str = "openai/gpt-4o"
    eval_model: str = "openai/gpt-4o"

    # Local multimodal embedding model (Hugging Face CLIP).
    clip_model: str = "openai/clip-vit-base-patch32"
    clip_device: str = "auto"
    embed_batch_size: int = 16

    # Local FAISS index.
    index_dir: Path = PROJECT_ROOT / "data" / "faiss_index"
    top_k: int = 5
    min_retrieval_score: float = 0.0

    # Text chunking (CLIP's text tower accepts 77 tokens).
    chunk_size: int = 400
    chunk_overlap: int = 80

    # Retrieval evaluator.
    eval_mode: str = "auto"  # auto | llm | local
    judge_max_chars: int = 1500

    # Refinement / answer generation.
    max_context_chars: int = 6000
    max_images: int = 3
    max_image_bytes: int = 8_000_000
    query_text_weight: float = 0.5

    # Web search.
    web_search_provider: str = "auto"  # auto | tavily | ddgs | wikipedia | none
    tavily_api_key: str | None = None
    web_results_per_query: int = 3
    web_max_queries: int = 3
    request_timeout: float = 20.0
    wiki_language: str = "en"

    # HTTP timeout for LLM calls (milliseconds).
    llm_timeout_ms: int = 180_000

    @classmethod
    def from_env(cls) -> "Settings":
        default_model = os.getenv("CRAG_MODEL") or "openai/gpt-4o"
        default_index = PROJECT_ROOT / "data" / "faiss_index"
        return cls(
            model=default_model,
            eval_model=os.getenv("CRAG_EVAL_MODEL") or default_model,
            clip_model=os.getenv("CRAG_CLIP_MODEL") or "openai/clip-vit-base-patch32",
            clip_device=os.getenv("CRAG_CLIP_DEVICE") or "auto",
            embed_batch_size=max(1, _env_int("CRAG_EMBED_BATCH_SIZE", 16)),
            index_dir=_env_path("CRAG_INDEX_DIR", default_index),
            top_k=max(1, _env_int("CRAG_TOP_K", 5)),
            min_retrieval_score=_env_float("CRAG_MIN_RETRIEVAL_SCORE", 0.0),
            chunk_size=max(100, _env_int("CRAG_CHUNK_SIZE", 400)),
            chunk_overlap=max(0, _env_int("CRAG_CHUNK_OVERLAP", 80)),
            eval_mode=(os.getenv("CRAG_EVAL_MODE") or "auto").strip().lower(),
            judge_max_chars=max(200, _env_int("CRAG_JUDGE_MAX_CHARS", 1500)),
            max_context_chars=max(1000, _env_int("CRAG_MAX_CONTEXT_CHARS", 6000)),
            max_images=max(0, _env_int("CRAG_MAX_IMAGES", 3)),
            max_image_bytes=max(0, _env_int("CRAG_MAX_IMAGE_BYTES", 8_000_000)),
            query_text_weight=min(1.0, max(0.0, _env_float("CRAG_QUERY_TEXT_WEIGHT", 0.5))),
            web_search_provider=(os.getenv("CRAG_WEB_SEARCH_PROVIDER") or "auto").strip().lower(),
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            web_results_per_query=max(1, _env_int("CRAG_WEB_RESULTS_PER_QUERY", 3)),
            web_max_queries=max(1, _env_int("CRAG_WEB_MAX_QUERIES", 3)),
            request_timeout=max(1.0, _env_float("CRAG_REQUEST_TIMEOUT", 20.0)),
            wiki_language=(os.getenv("CRAG_WIKI_LANGUAGE") or "en").strip().lower(),
            llm_timeout_ms=max(1000, _env_int("CRAG_LLM_TIMEOUT_MS", 180_000)),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings. Call ``get_settings.cache_clear()`` after changing env vars."""
    return Settings.from_env()
