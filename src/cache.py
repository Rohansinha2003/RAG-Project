"""
src/cache.py
In-memory embedding cache keyed by SHA-256 hash of the input text.
Thread-safe for asyncio via asyncio.Lock.
"""
from __future__ import annotations

import asyncio
import hashlib
from typing import Optional


class EmbeddingCache:
    """Simple in-memory dict cache for embeddings."""

    def __init__(self) -> None:
        self._store: dict[str, list[float]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    async def get(self, text: str) -> Optional[list[float]]:
        key = self._hash(text)
        async with self._lock:
            return self._store.get(key)

    async def set(self, text: str, embedding: list[float]) -> None:
        key = self._hash(text)
        async with self._lock:
            self._store[key] = embedding

    def get_sync(self, text: str) -> Optional[list[float]]:
        return self._store.get(self._hash(text))

    def set_sync(self, text: str, embedding: list[float]) -> None:
        self._store[self._hash(text)] = embedding

    def __len__(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        self._store.clear()


# Global singleton
embedding_cache = EmbeddingCache()
