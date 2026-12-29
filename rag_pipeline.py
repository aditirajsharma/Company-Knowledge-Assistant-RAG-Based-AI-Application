"""End-to-end Retrieval-Augmented Generation (RAG) pipeline.

Connects PDF ingestion, chunking, embeddings, ChromaDB search, and
grounded answer generation via the Gemini API (`google-genai`).
"""

from dataclasses import dataclass
from typing import Any, BinaryIO, Iterable

from src.chunker import chunk_pages
from src.config import Settings
from src.embeddings import EmbeddingModel
from src.pdf_loader import load_multiple_pdfs
from src.vector_store import RetrievedChunk, VectorStore

NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the uploaded company documents "
    "to answer your question."
)

SYSTEM_INSTRUCTION = (
    "You are a helpful Company Knowledge Assistant. "
    "Answer the user's question using ONLY the provided company document excerpts. "
    "Do not use outside knowledge or guess. "
    "If the excerpts do not contain enough information to answer the question, "
    "clearly state that the information is not available in the uploaded documents."
)


@dataclass(frozen=True)
class SourceReference:
    """Unique document + page citation shown alongside an answer."""

    source: str
    page_number: int
    similarity: float


@dataclass(frozen=True)
class RAGResponse:
    """Structured output from the RAG pipeline."""

    answer: str
    sources: list[SourceReference]
    found_context: bool


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a readable context block for the LLM."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[Excerpt {idx} | Source: {chunk.source}, Page {chunk.page_number}]\n{chunk.text}"
        )
    return "\n\n".join(sections)


def deduplicate_sources(chunks: list[RetrievedChunk]) -> list[SourceReference]:
    """Keep unique (source, page_number) citations, preserving highest similarity."""
    seen: set[tuple[str, int]] = set()
    unique_sources: list[SourceReference] = []

    for chunk in chunks:
        key = (chunk.source, chunk.page_number)
        if key not in seen:
            seen.add(key)
            unique_sources.append(
                SourceReference(
                    source=chunk.source,
                    page_number=chunk.page_number,
                    similarity=chunk.similarity,
                )
            )
    return unique_sources


class RAGPipeline:
    """Coordinates document ingestion and grounded question answering."""

    def __init__(
        self,
        settings: Settings,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        llm_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self._llm_client = llm_client

    def _get_llm_client(self) -> Any:
        """Lazily initialize the official Google GenAI client."""
        if self._llm_client is None:
            from google import genai

            api_key = self.settings.require_api_key()
            self._llm_client = genai.Client(api_key=api_key)
        return self._llm_client

    def ingest_pdfs(
        self, files: Iterable[tuple[BinaryIO | bytes, str]]
    ) -> tuple[int, list[str]]:
        """Extract, chunk, embed, and store uploaded PDFs in the vector database.

        Returns:
            A tuple of (chunks_added, error_messages).
        """
        pages, errors = load_multiple_pdfs(files)
        if not pages:
            return 0, errors

        chunks = chunk_pages(
            pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return 0, errors

        embeddings = self.embedding_model.embed_texts([chunk.text for chunk in chunks])
        added = self.vector_store.add_chunks(chunks, embeddings)
        return added, errors

    def answer_question(self, question: str, min_similarity: float = 0.25) -> RAGResponse:
        """Retrieve relevant context and generate a grounded answer with Gemini."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        query_embedding = self.embedding_model.embed_query(cleaned_question)
        retrieved = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.settings.top_k,
            min_similarity=min_similarity,
        )

        if not retrieved:
            return RAGResponse(
                answer=NO_CONTEXT_MESSAGE,
                sources=[],
                found_context=False,
            )

        context_block = format_context(retrieved)
        prompt = (
            f"Company Document Excerpts:\n{context_block}\n\n"
            f"Employee Question: {cleaned_question}"
        )

        client = self._get_llm_client()
        interaction = client.interactions.create(
            model=self.settings.gemini_model,
            system_instruction=SYSTEM_INSTRUCTION,
            input=prompt,
            store=False,
        )
        answer_text = (interaction.output_text or "").strip() or NO_CONTEXT_MESSAGE

        return RAGResponse(
            answer=answer_text,
            sources=deduplicate_sources(retrieved),
            found_context=True,
        )
