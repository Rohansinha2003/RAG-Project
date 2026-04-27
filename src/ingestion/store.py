"""
src/ingestion/store.py

Write chunks to ChromaDB.
Three collections: text_chunks, image_captions, table_rows.
Embeddings via OpenAI text-embedding-3-small with in-memory SHA256 cache.
"""
from __future__ import annotations

import hashlib
import uuid
from typing import Any

import chromadb
from chromadb import Collection
from openai import OpenAI

from src.cache import embedding_cache
from src.config import get_settings

# Collection names
TEXT_COLLECTION = "text_chunks"
IMAGE_COLLECTION = "image_captions"
TABLE_COLLECTION = "table_rows"


class ChromaStore:
    """
    Manages three ChromaDB collections and provides upsert/query helpers.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        
        provider = settings.llm_provider.lower()
        if provider == "lm_studio":
            self._oai = OpenAI(
                api_key="lm-studio",
                base_url=settings.lm_studio_base_url
            )
            self._embed_model = settings.lm_studio_embed_model
        else:
            self._oai = OpenAI(api_key=settings.openai_api_key)
            self._embed_model = settings.openai_embed_model

        # Get-or-create all three collections
        self.text_col: Collection = self._client.get_or_create_collection(TEXT_COLLECTION)
        self.image_col: Collection = self._client.get_or_create_collection(IMAGE_COLLECTION)
        self.table_col: Collection = self._client.get_or_create_collection(TABLE_COLLECTION)

    # ── Embedding ─────────────────────────────────────────────────────────────

    def embed(self, text: str) -> list[float]:
        """Embed a single string, using in-memory cache to skip recomputation."""
        cached = embedding_cache.get_sync(text)
        if cached is not None:
            return cached

        response = self._oai.embeddings.create(
            model=self._embed_model,
            input=[text],
        )
        vec = response.data[0].embedding
        embedding_cache.set_sync(text, vec)
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, hitting cache first for each."""
        results: list[list[float]] = []
        to_embed: list[tuple[int, str]] = []

        for i, text in enumerate(texts):
            cached = embedding_cache.get_sync(text)
            if cached is not None:
                results.append(cached)
            else:
                results.append([])  # placeholder
                to_embed.append((i, text))

        if to_embed:
            raw_texts = [t for _, t in to_embed]
            response = self._oai.embeddings.create(
                model=self._embed_model,
                input=raw_texts,
            )
            for (idx, text), emb_obj in zip(to_embed, response.data):
                vec = emb_obj.embedding
                embedding_cache.set_sync(text, vec)
                results[idx] = vec

        return results

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert_text_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Upsert text chunks into text_chunks collection."""
        return self._upsert_to_collection(self.text_col, chunks, chunk_type="text")

    def upsert_image_captions(self, captions: list[dict[str, Any]]) -> int:
        """Upsert image captions into image_captions collection."""
        return self._upsert_to_collection(self.image_col, captions, chunk_type="image")

    def upsert_table_rows(self, tables: list[dict[str, Any]]) -> int:
        """Upsert table rows into table_rows collection."""
        return self._upsert_to_collection(self.table_col, tables, chunk_type="table")

    def _upsert_to_collection(
        self,
        col: Collection,
        chunks: list[dict[str, Any]],
        chunk_type: str,
    ) -> int:
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        embeddings = self.embed_batch(texts)

        ids, docs, metas, vecs = [], [], [], []
        for chunk, vec in zip(chunks, embeddings):
            chunk_id = chunk.get("chunk_id") or str(uuid.uuid4())
            ids.append(chunk_id)
            docs.append(chunk["text"])
            vecs.append(vec)
            meta = {
                "page_number": chunk.get("page_number", 0),
                "source_file": chunk.get("source_file", ""),
                "chunk_type": chunk_type,
                "bbox": str(chunk.get("bbox", {})),
                "chunk_id": chunk_id,
            }
            if "image_b64" in chunk:
                meta["image_b64"] = chunk["image_b64"]
            metas.append(meta)

        col.upsert(ids=ids, documents=docs, embeddings=vecs, metadatas=metas)
        return len(ids)

    # ── Query ─────────────────────────────────────────────────────────────────

    def query_collection(
        self,
        collection: Collection,
        query_embedding: list[float],
        n_results: int = 20,
    ) -> list[dict[str, Any]]:
        """Query a collection and return standardised result dicts."""
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
        output: list[dict[str, Any]] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                    "score": 1.0 - dist,  # cosine sim approximation
                }
            )
        return output

    def get_all_texts(self, collection: Collection) -> list[tuple[str, str]]:
        """Return (doc_id, text) for all items in a collection (for BM25 index build)."""
        all_docs = collection.get(include=["documents"])
        return list(zip(all_docs["ids"], all_docs["documents"]))

    @property
    def collections(self) -> dict[str, Collection]:
        return {
            "text": self.text_col,
            "image": self.image_col,
            "table": self.table_col,
        }
