"""
src/ingestion/captioner.py

Caption embedded images using GPT-4o Vision API.
Caches results in SQLite to avoid re-calling the API on re-ingestion.
"""
from __future__ import annotations

import sqlite3
import hashlib
from pathlib import Path

from openai import OpenAI

from src.config import get_settings
from src.ingestion.parser import ImageBlock


_CAPTION_PROMPT = (
    "You are a technical document analyst. "
    "Describe this figure, chart, diagram, or image in 2-4 sentences. "
    "Be precise: mention axis labels, legend entries, notable trends, "
    "and any key numerical values visible. "
    "Write in third person, present tense, suitable for embedding in a RAG system."
)


class ImageCaptioner:
    """Captions ImageBlock objects using GPT-4o Vision, with SQLite caching."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client = OpenAI(api_key=self.settings.openai_api_key)
        self._db_path = Path(self.settings.sqlite_db_path)
        self._init_cache_table()

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _init_cache_table(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_caption_cache (
                    hash TEXT PRIMARY KEY,
                    caption TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _cache_get(self, img_hash: str) -> str | None:
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT caption FROM image_caption_cache WHERE hash = ?",
                (img_hash,),
            ).fetchone()
        return row[0] if row else None

    def _cache_set(self, img_hash: str, caption: str) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO image_caption_cache (hash, caption) VALUES (?, ?)",
                (img_hash, caption),
            )
            conn.commit()

    # ── Public API ────────────────────────────────────────────────────────────

    def caption(self, block: ImageBlock) -> str:
        """Return a text caption for an ImageBlock, using cache when available."""
        img_hash = hashlib.sha256(block.image_b64.encode()).hexdigest()

        cached = self._cache_get(img_hash)
        if cached:
            return cached

        caption = self._call_vision_api(block.image_b64)
        self._cache_set(img_hash, caption)
        return caption

    def caption_all(self, blocks: list[ImageBlock]) -> list[str]:
        """Caption a list of ImageBlocks, returning captions in order."""
        return [self.caption(b) for b in blocks]

    # ── Internal ──────────────────────────────────────────────────────────────

    def _call_vision_api(self, image_b64: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self.settings.openai_chat_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_b64}",
                                    "detail": "high",
                                },
                            },
                            {"type": "text", "text": _CAPTION_PROMPT},
                        ],
                    }
                ],
                max_tokens=300,
            )
            return response.choices[0].message.content or "No caption generated."
        except Exception as exc:
            return f"[Caption unavailable: {exc}]"
