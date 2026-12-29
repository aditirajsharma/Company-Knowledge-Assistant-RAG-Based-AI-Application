"""Unit tests for Phase 5 RAG pipeline."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from src.config import Settings
from src.rag_pipeline import (
    NO_CONTEXT_MESSAGE,
    RAGPipeline,
    SourceReference,
    deduplicate_sources,
    format_context,
)
from src.vector_store import RetrievedChunk
from tests.test_pdf_loader import _build_minimal_pdf
from tests.test_vector_store import _FakeChromaClient


def _test_settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        gemini_model="gemini-4-hydrogen",
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=500,
        chunk_overlap=100,
        top_k=4,
        chroma_persist_dir=Path("./data/chroma_db"),
        collection_name="test_collection",
    )


class TestRAGPipeline(unittest.TestCase):
    """Verify ingestion, retrieval grounding, fallback behavior, and citations."""

    def setUp(self) -> None:
        self.settings = _test_settings()
        self.embedder = MagicMock()
        from src.vector_store import VectorStore

        self.store = VectorStore(client=_FakeChromaClient())
        self.llm_client = MagicMock()
        self.pipeline = RAGPipeline(
            settings=self.settings,
            embedding_model=self.embedder,
            vector_store=self.store,
            llm_client=self.llm_client,
        )

    def test_ingest_pdfs_stores_chunks_and_collects_errors(self) -> None:
        self.embedder.embed_texts.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        valid_pdf = _build_minimal_pdf(["Employees receive 20 days of paid leave."])

        added, errors = self.pipeline.ingest_pdfs(
            [(valid_pdf, "handbook.pdf"), (b"bad", "corrupt.pdf")]
        )

        self.assertEqual(added, 1)
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.store.count(), 1)

    def test_answer_question_returns_no_context_message_when_nothing_matches(self) -> None:
        self.embedder.embed_query.return_value = [1.0, 0.0]

        response = self.pipeline.answer_question("What is the Mars office address?")

        self.assertFalse(response.found_context)
        self.assertEqual(response.answer, NO_CONTEXT_MESSAGE)
        self.assertEqual(response.sources, [])
        self.llm_client.interactions.create.assert_not_called()

    def test_answer_question_calls_gemini_with_context_and_returns_sources(self) -> None:
        self.embedder.embed_texts.return_value = [[1.0, 0.0]]
        self.embedder.embed_query.return_value = [1.0, 0.0]
        self.llm_client.interactions.create.return_value = SimpleNamespace(
            output_text="Employees get 20 days of paid leave."
        )

        valid_pdf = _build_minimal_pdf(["Employees receive 20 days of paid leave."])
        self.pipeline.ingest_pdfs([(valid_pdf, "handbook.pdf")])

        response = self.pipeline.answer_question("How many days of paid leave do we get?")

        self.assertTrue(response.found_context)
        self.assertEqual(response.answer, "Employees get 20 days of paid leave.")
        self.assertEqual(len(response.sources), 1)
        self.assertEqual(response.sources[0].source, "handbook.pdf")
        self.assertEqual(response.sources[0].page_number, 1)
        self.llm_client.interactions.create.assert_called_once()

    def test_deduplicate_sources_keeps_unique_document_and_page(self) -> None:
        chunks = [
            RetrievedChunk("c1", "a.pdf", 1, 0.92),
            RetrievedChunk("c2", "a.pdf", 1, 0.85),
            RetrievedChunk("c3", "b.pdf", 3, 0.80),
        ]
        sources = deduplicate_sources(chunks)
        self.assertEqual(
            sources,
            [
                SourceReference("a.pdf", 1, 0.92),
                SourceReference("b.pdf", 3, 0.80),
            ],
        )

    def test_format_context_includes_source_and_page(self) -> None:
        formatted = format_context([RetrievedChunk("Leave policy text", "hr.pdf", 4, 0.9)])
        self.assertIn("Source: hr.pdf, Page 4", formatted)
        self.assertIn("Leave policy text", formatted)


if __name__ == "__main__":
    unittest.main()
