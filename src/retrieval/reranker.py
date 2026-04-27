"""
src/retrieval/reranker.py

Cross-encoder reranking using sentence-transformers.
Model: cross-encoder/ms-marco-MiniLM-L-6-v2
Scores top-20 RRF-fused results against the original query → returns top-5.
"""
from __future__ import annotations

from typing import Any

from sentence_transformers import CrossEncoder

from src.config import get_settings

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """
    Loads the cross-encoder model once (lazy, on first call) and reranks candidates.
    MPS (Metal) is used automatically on Mac M2 when torch detects the backend.
    """

    _model: CrossEncoder | None = None

    @classmethod
    def _get_model(cls) -> CrossEncoder:
        if cls._model is None:
            import torch

            device = (
                "mps"
                if torch.backends.mps.is_available()
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            cls._model = CrossEncoder(_MODEL_NAME, device=device)
        return cls._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Score and sort candidates by cross-encoder relevance.

        Args:
            query      : original user query
            candidates : list of dicts with "text" key (from RRF)
            top_k      : how many to return; defaults to settings.top_k_rerank

        Returns:
            Sorted list (best first) with "rerank_score" added.
        """
        if top_k is None:
            top_k = get_settings().top_k_rerank

        if not candidates:
            return []

        model = self._get_model()
        pairs = [(query, c["text"]) for c in candidates]
        scores: list[float] = model.predict(pairs).tolist()

        scored = [
            {**cand, "rerank_score": score}
            for cand, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]
