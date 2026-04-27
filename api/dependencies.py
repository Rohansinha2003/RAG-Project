"""
api/dependencies.py
FastAPI dependency injection — singletons for store and retriever.
"""
from __future__ import annotations

from functools import lru_cache

from src.ingestion.store import ChromaStore
from src.retrieval.retriever import HybridRetriever


@lru_cache(maxsize=1)
def get_store() -> ChromaStore:
    return ChromaStore()


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    store = get_store()
    retriever = HybridRetriever(store)
    retriever.rebuild_bm25_indexes()
    return retriever
