"""Unit tests for Phase 1 configuration loading and validation."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from src.config import load_settings


class TestConfig(unittest.TestCase):
    """Verify environment variable loading and validation rules."""

    def test_defaults_when_env_not_set(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = load_settings()

        self.assertEqual(settings.gemini_model, "gemini-4-hydrogen")
        self.assertEqual(settings.embedding_model, "all-MiniLM-L6-v2")
        self.assertEqual(settings.chunk_size, 500)
        self.assertEqual(settings.chunk_overlap, 100)
        self.assertEqual(settings.top_k, 4)
        self.assertEqual(settings.chroma_persist_dir, Path("./data/vector_store"))

    def test_require_api_key_raises_when_missing(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=True):
            settings = load_settings()
            with self.assertRaises(ValueError):
                settings.require_api_key()

    def test_require_api_key_returns_key_when_present(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=True):
            settings = load_settings()
            self.assertEqual(settings.require_api_key(), "test-key-123")

    def test_invalid_chunk_overlap_raises(self) -> None:
        with patch.dict(os.environ, {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "100"}, clear=True):
            with self.assertRaises(ValueError):
                load_settings()


    def test_require_api_key_raises_for_your_placeholder(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "your_custom_placeholder"}, clear=True):
            settings = load_settings()
            self.assertFalse(settings.is_api_key_configured)
            with self.assertRaises(ValueError):
                settings.require_api_key()

if __name__ == "__main__":
    unittest.main()
