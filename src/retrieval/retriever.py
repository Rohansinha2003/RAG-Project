"""
src/retrieval/retriever.py

Orchestrates the full hybrid retrieval pipeline:
  1. HyDE query expansion → hypothetical embedding
  2. asyncio.gather over 3 ChromaDB collections (concurrent vector search)
  3. BM25 keyword search over merged corpus
  4. RRF fusion of vector + BM25 ranked lists
  5. Cross-encoder reranking → top-5 chunks

Returns final top-k chunks with full metadata for the generation step.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from src.ingestion.store import ChromaStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.hyde import HyDEExpander
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_retriever import VectorRetriever
from src.config import get_settings


class HybridRetriever:
    """
    Full hybrid retrieval pipeline.
    BM25 indexes are built once and updated on each ingestion.
    """

    def __init__(self, store: ChromaStore) -> None:
        self._store = store
        self._settings = get_settings()
        self._vector_ret = VectorRetriever(store)
        self._reranker = CrossEncoderReranker()
        self._hyde = HyDEExpander()

        # One BM25 index per collection
        self._bm25: dict[str, BM25Retriever] = {
            "text": BM25Retriever(),
            "image": BM25Retriever(),
            "table": BM25Retriever(),
        }

    def rebuild_bm25_indexes(self) -> None:
        """Reload BM25 indexes from ChromaDB (call after ingestion)."""
        col_map = {
            "text": self._store.text_col,
            "image": self._store.image_col,
            "table": self._store.table_col,
        }
        for name, col in col_map.items():
            corpus = self._store.get_all_texts(col)
            if corpus:
                self._bm25[name].build(corpus)

    async def retrieve(
        self, query: str
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """
        Full retrieval pipeline.

        Returns:
            (top_chunks, latency_breakdown)
            latency_breakdown keys: embed_ms, retrieve_ms, rerank_ms
        """
        latency: dict[str, float] = {}

        # ── 1. HyDE embedding ─────────────────────────────────────────────────
        t0 = time.perf_counter()
        hypo_embedding = await asyncio.get_event_loop().run_in_executor(
            None, self._hyde.expand, query
        )
        latency["embed_ms"] = (time.perf_counter() - t0) * 1000

        # ── 2. Concurrent vector search across 3 collections ──────────────────
        t1 = time.perf_counter()
        n = self._settings.top_k_fusion

        async def _vec_search(col_name: str):
            col = self._store.collections[col_name]
            return await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._vector_ret.search(hypo_embedding, col, n=n),
            )

        text_vec, image_vec, table_vec = await asyncio.gather(
            _vec_search("text"),
            _vec_search("image"),
            _vec_search("table"),
        )

        # ── 3. BM25 keyword search across 3 indexes ───────────────────────────
        async def _bm25_search(col_name: str):
            bm25 = self._bm25[col_name]
            return await asyncio.get_event_loop().run_in_executor(
                None, lambda: bm25.search(query, n=n)
            )

        text_bm25, image_bm25, table_bm25 = await asyncio.gather(
            _bm25_search("text"),
            _bm25_search("image"),
            _bm25_search("table"),
        )

        latency["retrieve_ms"] = (time.perf_counter() - t1) * 1000

        # ── 4. RRF fusion ─────────────────────────────────────────────────────
        all_lists = [
            l for l in [text_vec, image_vec, table_vec, text_bm25, image_bm25, table_bm25]
            if l
        ]

        if not all_lists:
            return [], latency

        fused = reciprocal_rank_fusion(*all_lists, k=self._settings.rrf_k)
        candidates = fused[: self._settings.top_k_fusion]

        # Enrich candidates that came from BM25 with metadata from ChromaDB
        for item in candidates:
            if "metadata" not in item or not item.get("metadata"):
                item["metadata"] = {
                    "chunk_id": item.get("doc_id", ""),
                    "source_file": "",
                    "page_number": 0,
                    "chunk_type": "text",
                }

        # ── 5. Cross-encoder reranking ─────────────────────────────────────────
        t2 = time.perf_counter()
        top_chunks = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._reranker.rerank(
                query, candidates, top_k=self._settings.top_k_rerank
            ),
        )
        latency["rerank_ms"] = (time.perf_counter() - t2) * 1000

        return top_chunks, latency
