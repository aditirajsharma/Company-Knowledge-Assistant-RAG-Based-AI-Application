"""Unit tests for Phase 3 text chunking."""

import unittest

from src.chunker import TextChunk, chunk_pages, chunk_text
from src.pdf_loader import ExtractedPage


class TestChunker(unittest.TestCase):
    """Verify chunk sizing, overlap, boundary snapping, and metadata preservation."""

    def test_short_text_returns_single_chunk(self) -> None:
        chunks = chunk_text("Short company policy.", chunk_size=100, chunk_overlap=20)
        self.assertEqual(chunks, ["Short company policy."])

    def test_empty_text_returns_empty_list(self) -> None:
        self.assertEqual(chunk_text("   \n\t  "), [])

    def test_long_text_splits_with_overlap(self) -> None:
        words = " ".join(f"word{i}" for i in range(40))
        chunks = chunk_text(words, chunk_size=60, chunk_overlap=15)

        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 60)

    def test_invalid_chunk_params_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=50, chunk_overlap=50)

    def test_chunk_pages_preserves_metadata_and_ids(self) -> None:
        pages = [
            ExtractedPage(
                text=" ".join(f"policy{i}" for i in range(30)),
                source="handbook.pdf",
                page_number=2,
            )
        ]
        chunks = chunk_pages(pages, chunk_size=60, chunk_overlap=10)

        self.assertGreater(len(chunks), 1)
        self.assertIsInstance(chunks[0], TextChunk)
        self.assertEqual(chunks[0].source, "handbook.pdf")
        self.assertEqual(chunks[0].page_number, 2)
        self.assertEqual(chunks[0].chunk_id, "handbook.pdf::p2::c0")
        self.assertEqual(chunks[1].chunk_id, "handbook.pdf::p2::c1")


if __name__ == "__main__":
    unittest.main()
