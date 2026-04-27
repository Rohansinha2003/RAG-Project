"""
src/retrieval/vector_retriever.py

Vector search against a ChromaDB collection using pre-embedded query vectors.
"""
from __future__ import annotations

from typing import Any

import chromadb
from chromadb import Collection

from src.ingestion.store import ChromaStore


class VectorRetriever:
    """
    Queries a ChromaDB collection with an embedding vector.
    """

    def __init__(self, store: ChromaStore) -> None:
        self._store = store

    def search(
        self,
        query_embedding: list[float],
        collection: Collection,
        n: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Run vector search on a single collection.

        Returns:
            list of {"doc_id": str, "text": str, "score": float, "rank": int, "metadata": dict}
        """
        raw = self._store.query_collection(collection, query_embedding, n_results=n)

        results: list[dict[str, Any]] = []
        for rank, item in enumerate(raw, start=1):
            results.append(
                {
                    "doc_id": item["metadata"].get("chunk_id", ""),
                    "text": item["text"],
                    "score": item["score"],
                    "rank": rank,
                    "metadata": item["metadata"],
                }
            )
        return results
