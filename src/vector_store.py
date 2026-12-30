"""Vector database storage and semantic similarity search using ChromaDB."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.chunker import TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A search result returned from ChromaDB with its similarity score."""

    text: str
    source: str
    page_number: int
    similarity: float


class VectorStore:
    """Manages storing and querying document chunk embeddings in ChromaDB."""

    def __init__(
        self,
        persist_dir: Path | str | None = "./data/vector_store",
        collection_name: str = "company_knowledge",
        client: Any | None = None,
    ) -> None:
        self.collection_name = collection_name

        if client is not None:
            self._client = client
        else:
            import chromadb

            if persist_dir is None:
                self._client = chromadb.EphemeralClient()
            else:
                Path(persist_dir).mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(path=str(persist_dir))

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return the number of chunks currently stored in the collection."""
        return self._collection.count()

    def clear(self) -> None:
        """Delete all stored chunks by recreating the collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        """Store or update text chunks and their embeddings in ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Number of chunks ({len(chunks)}) must match embeddings ({len(embeddings)})."
            )
        if not chunks:
            return 0

        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk.source,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        min_similarity: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Find the top-k most semantically similar chunks for a query embedding."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            # For cosine space, ChromaDB returns distance = 1 - cosine_similarity.
            similarity = 1.0 - float(dist)
            if similarity >= min_similarity:
                results.append(
                    RetrievedChunk(
                        text=doc,
                        source=str(meta.get("source", "unknown")),
                        page_number=int(meta.get("page_number", 0)),
                        similarity=similarity,
                    )
                )

        return results
