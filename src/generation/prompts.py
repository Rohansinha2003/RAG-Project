"""
src/generation/prompts.py

System and user prompt templates for the RAG generation step.
Enforces citation of source chunks in every response.
"""
from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """\
You are a precise, factual assistant powered by a Retrieval-Augmented Generation (RAG) system.

Rules you MUST follow:
1. Base every claim ONLY on the provided context chunks.
2. After each factual claim, cite the source using the format [source: <source_file>, page <page_number>, chunk <chunk_id>].
3. If the answer cannot be found in the context, say "I don't have enough information in the provided documents to answer this."
4. Do NOT fabricate facts, statistics, or references.
5. Structure your response clearly: use headings, bullet points, or numbered lists when appropriate.
6. Keep the response concise and directly relevant to the question.
"""


def build_user_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    """Build the user turn message with retrieved context embedded."""
    context_parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        source_file = meta.get("source_file", "unknown")
        page_number = meta.get("page_number", "?")
        chunk_id = meta.get("chunk_id", f"chunk_{i}")
        chunk_type = meta.get("chunk_type", "text")

        context_parts.append(
            f"[Chunk {i} | type={chunk_type} | file={source_file} | page={page_number} | id={chunk_id}]\n"
            f"{chunk['text']}"
        )

    context_str = "\n\n---\n\n".join(context_parts)

    return (
        f"Context chunks retrieved from the document corpus:\n\n"
        f"{context_str}\n\n"
        f"---\n\n"
        f"Question: {query}\n\n"
        f"Answer (with citations):"
    )
