"""Unit tests for Phase 4 ChromaDB vector store."""

import math
import unittest

from src.chunker import TextChunk
from src.vector_store import RetrievedChunk, VectorStore


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - (dot / (norm_a * norm_b))


class _FakeCollection:
    """In-memory stand-in for a ChromaDB collection for fast unit testing."""

    def __init__(self) -> None:
        self.records: dict[str, dict] = {}

    def count(self) -> int:
        return len(self.records)

    def upsert(self, ids, documents, embeddings, metadatas) -> None:
        for cid, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
            self.records[cid] = {"doc": doc, "emb": emb, "meta": meta}

    def query(self, query_embeddings, n_results, include):
        q = query_embeddings[0]
        scored = [
            (_cosine_distance(q, rec["emb"]), rec) for rec in self.records.values()
        ]
        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "documents": [[item[1]["doc"] for item in top]],
            "metadatas": [[item[1]["meta"] for item in top]],
            "distances": [[item[0] for item in top]],
        }


class _FakeChromaClient:
    """In-memory stand-in for a ChromaDB client."""

    def __init__(self) -> None:
        self.collections: dict[str, _FakeCollection] = {}

    def get_or_create_collection(self, name: str, metadata=None):
        if name not in self.collections:
            self.collections[name] = _FakeCollection()
        return self.collections[name]

    def delete_collection(self, name: str) -> None:
        self.collections.pop(name, None)


class TestVectorStore(unittest.TestCase):
    """Verify chunk storage, similarity search, filtering, and clearing."""

    def setUp(self) -> None:
        self.store = VectorStore(client=_FakeChromaClient())

    def test_add_and_search_returns_most_similar_chunk_first(self) -> None:
        chunks = [
            TextChunk("a::p1::c0", "Paid time off is 20 days.", "a.pdf", 1, 0),
            TextChunk("b::p2::c0", "Office Wi-Fi password is secret.", "b.pdf", 2, 0),
        ]
        embeddings = [[1.0, 0.0], [0.0, 1.0]]

        added = self.store.add_chunks(chunks, embeddings)
        self.assertEqual(added, 2)
        self.assertEqual(self.store.count(), 2)

        results = self.store.search(query_embedding=[0.98, 0.02], top_k=2)
        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0], RetrievedChunk)
        self.assertEqual(results[0].source, "a.pdf")
        self.assertEqual(results[0].page_number, 1)
        self.assertGreater(results[0].similarity, results[1].similarity)

    def test_search_on_empty_store_returns_empty_list(self) -> None:
        self.assertEqual(self.store.search([1.0, 0.0], top_k=4), [])

    def test_min_similarity_filters_unrelated_chunks(self) -> None:
        chunks = [TextChunk("a::p1::c0", "Leave policy", "a.pdf", 1, 0)]
        self.store.add_chunks(chunks, [[1.0, 0.0]])

        results = self.store.search([0.0, 1.0], top_k=4, min_similarity=0.5)
        self.assertEqual(results, [])

    def test_mismatched_chunks_and_embeddings_raises(self) -> None:
        chunks = [TextChunk("a::p1::c0", "Leave policy", "a.pdf", 1, 0)]
        with self.assertRaises(ValueError):
            self.store.add_chunks(chunks, [])

    def test_clear_empties_collection(self) -> None:
        chunks = [TextChunk("a::p1::c0", "Leave policy", "a.pdf", 1, 0)]
        self.store.add_chunks(chunks, [[1.0, 0.0]])
        self.assertEqual(self.store.count(), 1)

        self.store.clear()
        self.assertEqual(self.store.count(), 0)


if __name__ == "__main__":
    unittest.main()
