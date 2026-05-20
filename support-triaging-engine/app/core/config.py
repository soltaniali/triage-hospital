"""Core configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings with env-var overrides."""

    # --- LLM ---
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-5.1")
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.metisai.ir/openai/v1")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "3"))

    # --- Semantic Cache ---
    CACHE_SIMILARITY_THRESHOLD: float = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.90"))
    CACHE_PERSIST_DIR: str = os.getenv("CACHE_PERSIST_DIR", "./chroma_data")

    # --- Hierarchical Cache (L1 + L2) ---
    L1_CACHE_SIZE: int = int(os.getenv("L1_CACHE_SIZE", "512"))
    L2_MAX_ENTRIES_PER_CLUSTER: int = int(os.getenv("L2_MAX_ENTRIES_PER_CLUSTER", "100"))
    L2_PRUNE_THRESHOLD: float = float(os.getenv("L2_PRUNE_THRESHOLD", "0.85"))

    # --- Embeddings (OpenAI-compatible remote API) ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    EMBEDDING_BASE_URL: str = os.getenv(
        "EMBEDDING_BASE_URL", "https://api.metisai.ir/openai/v1"
    )
    EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY", "")
    EMBEDDING_TIMEOUT_SECONDS: int = int(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "30"))

    # --- Context Optimization ---
    CONTEXT_MAX_CHARS: int = int(os.getenv("CONTEXT_MAX_CHARS", "3000"))
    CONTEXT_COMPRESSION_RATIO: float = float(os.getenv("CONTEXT_COMPRESSION_RATIO", "0.8"))
    CONTEXT_KEEP_LAST_N_TURNS: int = int(os.getenv("CONTEXT_KEEP_LAST_N_TURNS", "3"))

    # --- Output Safety ---
    SAFETY_ENABLED: bool = os.getenv("SAFETY_ENABLED", "true").lower() == "true"
    SAFETY_STRICT_MODE: bool = os.getenv("SAFETY_STRICT_MODE", "false").lower() == "true"
    SAFETY_FALLBACK_RESPONSE: str = os.getenv(
        "SAFETY_FALLBACK_RESPONSE",
        "Your request has been received and will be reviewed by our team.",
    )

    # --- Output Guarantees ---
    OUTPUT_GUARANTEE_STRICT: bool = os.getenv("OUTPUT_GUARANTEE_STRICT", "true").lower() == "true"
    NO_HALLUCINATION_GUARD: bool = os.getenv("NO_HALLUCINATION_GUARD", "true").lower() == "true"
    FALLBACK_ON_ERROR: bool = os.getenv("FALLBACK_ON_ERROR", "true").lower() == "true"

    # --- Server ---
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


@lru_cache()
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
