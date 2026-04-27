"""
src/retrieval/hyde.py

HyDE (Hypothetical Document Embedding) query expansion.

Given a user query, GPT-4o generates a hypothetical answer document.
That document is embedded and used as the retrieval query vector — this
shifts the search space toward likely answer content.
"""
from __future__ import annotations

from openai import OpenAI

from src.cache import embedding_cache
from src.config import get_settings

_HYDE_SYSTEM = (
    "You are a knowledgeable assistant. "
    "Given a question, write a concise but detailed hypothetical answer "
    "that the ideal source document might contain. "
    "Write in factual, document-style prose. Do NOT mention that this is hypothetical."
)


class HyDEExpander:
    """Generates a hypothetical answer and returns its embedding."""

    def __init__(self) -> None:
        self._settings = get_settings()
        provider = self._settings.llm_provider.lower()
        if provider == "lm_studio":
            self._client = OpenAI(
                api_key="lm-studio",
                base_url=self._settings.lm_studio_base_url
            )
            self._chat_model = self._settings.lm_studio_model
            self._embed_model = self._settings.lm_studio_embed_model
        else:
            self._client = OpenAI(api_key=self._settings.openai_api_key)
            self._chat_model = self._settings.openai_chat_model
            self._embed_model = self._settings.openai_embed_model

    def expand(self, query: str) -> list[float]:
        """
        1. Generate a hypothetical answer for the query via GPT-4o.
        2. Embed the answer (with cache).
        3. Return the embedding vector.
        """
        hypo_answer = self._generate_hypothesis(query)
        return self._embed(hypo_answer)

    def _generate_hypothesis(self, query: str) -> str:
        try:
            # Mistral doesn't support "system" role — merge into user turn
            if self._settings.llm_provider.lower() == "lm_studio":
                messages = [{"role": "user", "content": f"{_HYDE_SYSTEM}\n\n{query}"}]
            else:
                messages = [
                    {"role": "system", "content": _HYDE_SYSTEM},
                    {"role": "user", "content": query},
                ]
            resp = self._client.chat.completions.create(
                model=self._chat_model,
                messages=messages,
                max_tokens=300,
                temperature=0.0,
            )
            return resp.choices[0].message.content or query
        except Exception:
            # Fallback: just embed the query directly
            return query

    def _embed(self, text: str) -> list[float]:
        cached = embedding_cache.get_sync(text)
        if cached is not None:
            return cached

        response = self._client.embeddings.create(
            model=self._embed_model,
            input=[text],
        )
        vec = response.data[0].embedding
        embedding_cache.set_sync(text, vec)
        return vec
