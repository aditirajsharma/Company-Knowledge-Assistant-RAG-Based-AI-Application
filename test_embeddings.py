"""Unit tests for Phase 3 embedding wrapper."""

import unittest
from unittest.mock import MagicMock

from src.embeddings import EmbeddingModel


class _FakeVector:
    """Minimal stand-in for a NumPy array returned by SentenceTransformer.encode."""

    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return self._values


class TestEmbeddings(unittest.TestCase):
    """Verify embedding helper behavior without downloading large models in unit tests."""

    def test_embed_texts_returns_empty_for_empty_input(self) -> None:
        model = EmbeddingModel()
        self.assertEqual(model.embed_texts([]), [])

    def test_embed_texts_converts_vectors_to_float_lists(self) -> None:
        model = EmbeddingModel()
        fake_st = MagicMock()
        fake_st.encode.return_value = [_FakeVector([0.1, 0.2]), _FakeVector([0.3, 0.4])]
        model._model = fake_st

        result = model.embed_texts(["hello", "world"])

        fake_st.encode.assert_called_once_with(["hello", "world"], normalize_embeddings=True)
        self.assertEqual(result, [[0.1, 0.2], [0.3, 0.4]])

    def test_embed_query_rejects_blank_input(self) -> None:
        model = EmbeddingModel()
        with self.assertRaises(ValueError):
            model.embed_query("   ")

    def test_embed_query_returns_single_vector(self) -> None:
        model = EmbeddingModel()
        fake_st = MagicMock()
        fake_st.encode.return_value = [_FakeVector([0.5, 0.6])]
        model._model = fake_st

        vector = model.embed_query("What is the leave policy?")
        self.assertEqual(vector, [0.5, 0.6])


if __name__ == "__main__":
    unittest.main()
