"""Headless Streamlit UI tests using st.testing.v1.AppTest."""

from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import Settings
from src.rag_pipeline import RAGResponse, SourceReference


APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "app.py")


def _make_fake_settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        gemini_model="gemini-4-hydrogen",
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=500,
        chunk_overlap=100,
        top_k=4,
        chroma_persist_dir=Path("./data/chroma_db"),
        collection_name="test_ui",
    )


class TestStreamlitApp(unittest.TestCase):
    """Verify Streamlit UI rendering, chat interaction, and sidebar actions."""

    def setUp(self) -> None:
        st.cache_resource.clear()

    def _run_app_with_mocks(self):
        fake_store = MagicMock()
        fake_store.count.return_value = 3

        fake_pipeline = MagicMock()
        fake_pipeline.answer_question.return_value = RAGResponse(
            answer="Employees receive 20 days of paid leave.",
            sources=[SourceReference(source="handbook.pdf", page_number=2, similarity=0.88)],
            found_context=True,
        )

        with (
            patch("src.config.load_settings", return_value=_make_fake_settings()),
            patch("src.embeddings.EmbeddingModel", return_value=MagicMock()),
            patch("src.vector_store.VectorStore", return_value=fake_store),
            patch("src.rag_pipeline.RAGPipeline", return_value=fake_pipeline),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            return at, fake_store, fake_pipeline

    def test_initial_render_has_no_exceptions(self) -> None:
        at, _, _ = self._run_app_with_mocks()

        self.assertFalse(at.exception)
        self.assertTrue(any("Ask your" in h.value for h in at.html))
        self.assertTrue(any("3 chunks indexed" in h.value for h in at.html))
        self.assertEqual(at.sidebar.metric[0].value, "3")
        self.assertEqual(len(at.file_uploader(key="hero_pdf_uploader")), 1)

    def test_chat_submission_renders_answer_and_sources(self) -> None:
        fake_store = MagicMock()
        fake_store.count.return_value = 2

        fake_pipeline = MagicMock()
        fake_pipeline.answer_question.return_value = RAGResponse(
            answer="Employees receive 20 days of paid leave.",
            sources=[SourceReference(source="handbook.pdf", page_number=2, similarity=0.88)],
            found_context=True,
        )

        with (
            patch("src.config.load_settings", return_value=_make_fake_settings()),
            patch("src.embeddings.EmbeddingModel", return_value=MagicMock()),
            patch("src.vector_store.VectorStore", return_value=fake_store),
            patch("src.rag_pipeline.RAGPipeline", return_value=fake_pipeline),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.chat_input(key="chat_input").set_value("How much PTO do we get?").run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["messages"]), 2)
            self.assertEqual(
                at.session_state["messages"][1]["content"],
                "Employees receive 20 days of paid leave.",
            )

            # Clear chat history button should empty messages
            at.sidebar.button(key="clear_chat").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["messages"], [])

    def test_reset_knowledge_base_calls_store_clear(self) -> None:
        fake_store = MagicMock()
        fake_store.count.return_value = 0

        with (
            patch("src.config.load_settings", return_value=_make_fake_settings()),
            patch("src.embeddings.EmbeddingModel", return_value=MagicMock()),
            patch("src.vector_store.VectorStore", return_value=fake_store),
            patch("src.rag_pipeline.RAGPipeline", return_value=MagicMock()),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.session_state["uploaded_docs"] = ["handbook.pdf"]
            at.sidebar.button(key="reset_kb").click().run()

            self.assertFalse(at.exception)
            fake_store.clear.assert_called_once()
            self.assertEqual(at.session_state["uploaded_docs"], [])


if __name__ == "__main__":
    unittest.main()
