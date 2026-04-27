"""
src/retrieval/fusion.py

Reciprocal Rank Fusion (RRF) to merge BM25 and vector search ranked lists.
RRF formula: score(d) = Σ_r  1 / (k + rank_r(d))     k=60 by default.
"""
from __future__ import annotations

from typing import Any

from src.config import get_settings


def reciprocal_rank_fusion(
    *ranked_lists: list[dict[str, Any]],
    k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Fuse multiple ranked lists using RRF.

    Each item in a ranked list must have:
        - "doc_id"   : unique identifier
        - "rank"     : 1-based rank position
        - "text"     : document text
        - "metadata" : optional metadata dict

    Returns a single merged list sorted by descending RRF score.
    """
    if k is None:
        k = get_settings().rrf_k

    # Accumulate scores
    scores: dict[str, float] = {}
    doc_store: dict[str, dict[str, Any]] = {}

    for ranked_list in ranked_lists:
        for item in ranked_list:
            doc_id = item.get("doc_id", "")
            if not doc_id:
                continue
            rank = item.get("rank", 1)
            rrf_score = 1.0 / (k + rank)
            scores[doc_id] = scores.get(doc_id, 0.0) + rrf_score

            # Keep doc metadata from first list that has it
            if doc_id not in doc_store:
                doc_store[doc_id] = item

    # Build fused result list, sorted by score desc
    fused: list[dict[str, Any]] = []
    for rank, (doc_id, score) in enumerate(
        sorted(scores.items(), key=lambda x: x[1], reverse=True), start=1
    ):
        entry = dict(doc_store[doc_id])
        entry["rrf_score"] = score
        entry["rank"] = rank
        fused.append(entry)

    return fused
