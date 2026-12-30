"""End-to-end integration tests for the Company Knowledge Assistant RAG flow."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from src.config import Settings
from src.rag_pipeline import NO_CONTEXT_MESSAGE, RAGPipeline
from src.vector_store import VectorStore
from tests.test_pdf_loader import _build_minimal_pdf
from tests.test_vector_store import _FakeChromaClient


def _keyword_embed(text: str) -> list[float]:
    """Deterministic 3D embedding based on topic keywords for retrieval accuracy tests."""
    lower = text.lower()
    return [
        1.0 if any(w in lower for w in ("leave", "vacation", "pto", "holiday")) else 0.0,
        1.0 if any(w in lower for w in ("password", "security", "vpn", "mfa")) else 0.0,
        1.0 if any(w in lower for w in ("expense", "travel", "reimbursement")) else 0.0,
    ]


class TestEndToEndRAG(unittest.TestCase):
    """Verify multi-PDF upload, retrieval accuracy, edge cases, and fallback behavior."""

    def setUp(self) -> None:
        self.settings = Settings(
            gemini_api_key="test-key",
            gemini_model="gemini-4-hydrogen",
            embedding_model="all-MiniLM-L6-v2",
            chunk_size=500,
            chunk_overlap=100,
            top_k=2,
            chroma_persist_dir=Path("./data/vector_store"),
            collection_name="e2e_test",
        )
        self.embedder = MagicMock()
        self.embedder.embed_texts.side_effect = lambda texts: [_keyword_embed(t) for t in texts]
        self.embedder.embed_query.side_effect = _keyword_embed

        self.store = VectorStore(client=_FakeChromaClient())
        self.llm_client = MagicMock()
        self.llm_client.interactions.create.return_value = SimpleNamespace(
            output_text="Grounded answer from company docs."
        )
        self.pipeline = RAGPipeline(
            settings=self.settings,
            embedding_model=self.embedder,
            vector_store=self.store,
            llm_client=self.llm_client,
        )

    def test_multi_pdf_upload_handles_valid_invalid_and_empty_files(self) -> None:
        hr_pdf = _build_minimal_pdf(["Employees receive 20 days of annual PTO leave."])
        sec_pdf = _build_minimal_pdf(["All employees must enable MFA and use VPN."])
        empty_pdf = _build_minimal_pdf([""])

        added, errors = self.pipeline.ingest_pdfs(
            [
                (hr_pdf, "hr_policy.pdf"),
                (sec_pdf, "security.pdf"),
                (empty_pdf, "blank.pdf"),
                (b"not a pdf", "broken.pdf"),
                (b"plain text", "notes.txt"),
            ]
        )

        self.assertEqual(added, 2)
        self.assertEqual(len(errors), 3)
        self.assertEqual(self.store.count(), 2)

    def test_retrieval_accuracy_selects_matching_document_and_page(self) -> None:
        hr_pdf = _build_minimal_pdf(
            ["Company overview.", "Employees receive 20 days of annual PTO leave."]
        )
        sec_pdf = _build_minimal_pdf(["All employees must enable MFA and use VPN."])

        self.pipeline.ingest_pdfs([(hr_pdf, "hr_policy.pdf"), (sec_pdf, "security.pdf")])

        response = self.pipeline.answer_question("How do I configure VPN and MFA security?")

        self.assertTrue(response.found_context)
        self.assertEqual(response.sources[0].source, "security.pdf")
        self.assertEqual(response.sources[0].page_number, 1)

    def test_question_with_no_relevant_answer_returns_fallback(self) -> None:
        hr_pdf = _build_minimal_pdf(["Employees receive 20 days of annual PTO leave."])
        self.pipeline.ingest_pdfs([(hr_pdf, "hr_policy.pdf")])

        response = self.pipeline.answer_question("What is the cafeteria lunch menu?")

        self.assertFalse(response.found_context)
        self.assertEqual(response.answer, NO_CONTEXT_MESSAGE)
        self.assertEqual(response.sources, [])
        self.llm_client.interactions.create.assert_not_called()

    def test_blank_question_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.pipeline.answer_question("   ")

    def test_reuploading_same_pdf_upserts_without_duplicating_chunks(self) -> None:
        hr_pdf = _build_minimal_pdf(["Employees receive 20 days of annual PTO leave."])

        self.pipeline.ingest_pdfs([(hr_pdf, "hr_policy.pdf")])
        self.assertEqual(self.store.count(), 1)

        self.pipeline.ingest_pdfs([(hr_pdf, "hr_policy.pdf")])
        self.assertEqual(self.store.count(), 1)


if __name__ == "__main__":
    unittest.main()
