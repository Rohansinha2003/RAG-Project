"""
src/generation/generator.py

Streaming answer generation.
Primary:  GPT-4o via OpenAI SDK
Fallback: Ollama Llama 3 8B (Metal-accelerated on M2) via httpx streaming
"""
from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from openai import AsyncOpenAI

from src.config import get_settings
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.tracing import get_tracer


class StreamingGenerator:
    """
    Async streaming generator.
    Yields SSE-compatible strings: either token text or a final [DONE] JSON blob.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._async_oai = AsyncOpenAI(api_key=self._settings.openai_api_key)
        self._async_lm = AsyncOpenAI(
            api_key="lm-studio", 
            base_url=self._settings.lm_studio_base_url
        )

    async def generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> AsyncGenerator[str, None]:
        # Only apply LangSmith tracing if explicitly enabled
        if self._settings.langchain_tracing_v2.lower() == "true" and self._settings.langchain_api_key:
            try:
                from langsmith import traceable

                @traceable(name="RAG Generation", project_name=self._settings.langchain_project)
                async def _traced_gen():
                    async for t in self._inner_generate(query, chunks):
                        yield t

                async for token in _traced_gen():
                    yield token
                return
            except Exception:
                pass  # Fall through to untraced generation

        async for token in self._inner_generate(query, chunks):
            yield token

    async def _inner_generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> AsyncGenerator[str, None]:
        """
        Stream an answer token-by-token.
        Yields plain text tokens during streaming, then a final JSON blob.
        """
        t_start = time.perf_counter()
        user_msg = build_user_prompt(query, chunks)

        provider = self._settings.llm_provider.lower()

        if provider == "openai" and self._settings.openai_api_key:
            async for token in self._stream_openai(user_msg):
                yield token
        else:
            async for token in self._stream_lm_studio(user_msg):
                yield token

        gen_ms = (time.perf_counter() - t_start) * 1000
        # Yield a final metadata frame
        yield f"\n\n[DONE_META]{json.dumps({'generate_ms': gen_ms})}"

    # ── OpenAI streaming ──────────────────────────────────────────────────────

    async def _stream_openai(self, user_msg: str) -> AsyncGenerator[str, None]:
        try:
            stream = await self._async_oai.chat.completions.create(
                model=self._settings.openai_chat_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                stream=True,
                temperature=0.1,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
        except Exception as exc:
            yield f"\n[OpenAI error, falling back to LM Studio: {exc}]\n"
            async for token in self._stream_lm_studio(user_msg):
                yield token

    # ── LM Studio streaming ───────────────────────────────────────────────────

    async def _stream_lm_studio(self, user_msg: str) -> AsyncGenerator[str, None]:
        # Mistral (and some other models) don't support the "system" role.
        # Merge system prompt into the user turn instead.
        merged_user_msg = f"{SYSTEM_PROMPT}\n\n{user_msg}"
        try:
            stream = await self._async_lm.chat.completions.create(
                model=self._settings.lm_studio_model,
                messages=[
                    {"role": "user", "content": merged_user_msg},
                ],
                stream=True,
                temperature=0.1,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
        except Exception as exc:
            yield f"\n[LM Studio error: {exc}. Ensure LM Studio is running on {self._settings.lm_studio_base_url}]\n"
