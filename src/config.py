"""Centralized configuration for the Company Knowledge Assistant.

Reads settings from environment variables (and an optional `.env` file)
so secrets like API keys are never hardcoded in source code.
"""

from dataclasses import dataclass
import os
from pathlib import Path


def _load_dotenv_if_available() -> None:
    """Load variables from a `.env` file if `python-dotenv` is installed."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        # Allows configuration tests to run even before dependencies are installed.
        pass


def _get_int_env(name: str, default: int) -> int:
    """Read an integer environment variable with a clear error if invalid."""
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw_value!r}.") from exc


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    gemini_api_key: str
    gemini_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    chroma_persist_dir: Path
    collection_name: str

    @property
    def is_api_key_configured(self) -> bool:
        """Return True when a non-placeholder Gemini API key is set."""
        return bool(self.gemini_api_key) and not self.gemini_api_key.startswith("your_")

    def require_api_key(self) -> str:
        """Return the Gemini API key or raise a helpful error if it is missing."""
        if not self.is_api_key_configured:
            raise ValueError(
                "GEMINI_API_KEY is not configured. "
                "Copy .env.example to .env and set your Gemini API key."
            )
        return self.gemini_api_key


def load_settings() -> Settings:
    """Load and return application settings from the environment."""
    _load_dotenv_if_available()

    chunk_size = _get_int_env("CHUNK_SIZE", 500)
    chunk_overlap = _get_int_env("CHUNK_OVERLAP", 100)
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=_get_int_env("TOP_K", 4),
        chroma_persist_dir=Path(os.getenv("CHROMA_PERSIST_DIR", "./data/vector_store")),
        collection_name=os.getenv("CHROMA_COLLECTION", "company_knowledge").strip(),
    )
