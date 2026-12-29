"""Generate vector embeddings locally using Sentence Transformers."""

from typing import Any


class EmbeddingModel:
    """Thin wrapper around SentenceTransformer with lazy model loading."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        """Load the SentenceTransformer model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Convert a list of text strings into embedding vectors."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Convert a single user question into an embedding vector."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty.")
        return self.embed_texts([cleaned])[0]
