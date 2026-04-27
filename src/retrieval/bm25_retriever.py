"""
src/retrieval/bm25_retriever.py

BM25 keyword search using rank_bm25 library.
The index is built from all documents in a ChromaDB collection at startup.
"""
from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if t]


class BM25Retriever:
    """
    Wraps BM25Okapi over a corpus of (doc_id, text) tuples.
    Call rebuild() to update the index when new documents are ingested.
    """

    def __init__(self) -> None:
        self._corpus_ids: list[str] = []
        self._corpus_texts: list[str] = []
        self._bm25: BM25Okapi | None = None

    def build(self, corpus: list[tuple[str, str]]) -> None:
        """
        Build/rebuild the BM25 index.

        Args:
            corpus: list of (doc_id, text) tuples
        """
        self._corpus_ids = [c[0] for c in corpus]
        self._corpus_texts = [c[1] for c in corpus]
        tokenized = [_tokenize(t) for t in self._corpus_texts]
        self._bm25 = BM25Okapi(tokenized)

    def search(self, query: str, n: int = 20) -> list[dict[str, Any]]:
        """
        Return up to n results sorted by BM25 score (descending).

        Returns:
            list of {"doc_id": str, "text": str, "score": float, "rank": int}
        """
        if self._bm25 is None or not self._corpus_ids:
            return []

        tokens = _tokenize(query)
        scores: list[float] = self._bm25.get_scores(tokens).tolist()

        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )

        results: list[dict[str, Any]] = []
        for rank, (idx, score) in enumerate(ranked[:n], start=1):
            if score <= 0:
                break
            results.append(
                {
                    "doc_id": self._corpus_ids[idx],
                    "text": self._corpus_texts[idx],
                    "score": score,
                    "rank": rank,
                }
            )
        return results

    def __len__(self) -> int:
        return len(self._corpus_ids)
