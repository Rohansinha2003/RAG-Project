"""
api/routes/query.py

POST /query
Accepts a query, runs hybrid retrieval + streaming generation.
Returns a StreamingResponse (SSE) with tokens and a final metadata frame.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from api.schemas import ChunkSource, LatencyBreakdown, QueryRequest, QueryResponse
from api.dependencies import get_retriever
from src.evaluation.profiler import record_latency
from src.generation.generator import StreamingGenerator
from src.retrieval.retriever import HybridRetriever

router = APIRouter()

_generator = StreamingGenerator()


def _query_hash(query: str) -> str:
    return hashlib.sha256(query.encode()).hexdigest()[:16]


def _build_sources(chunks: list[dict]) -> list[ChunkSource]:
    sources = []
    for c in chunks:
        meta = c.get("metadata", {})
        sources.append(
            ChunkSource(
                chunk_id=meta.get("chunk_id", ""),
                source_file=meta.get("source_file", ""),
                page_number=int(meta.get("page_number", 0)),
                chunk_type=meta.get("chunk_type", "text"),
                text_preview=c.get("text", "")[:200],
                rerank_score=c.get("rerank_score"),
                rrf_score=c.get("rrf_score"),
                image_b64=meta.get("image_b64"),
            )
        )
    return sources


@router.post("/query")
async def query(
    body: QueryRequest,
    retriever: HybridRetriever = Depends(get_retriever),
) -> StreamingResponse:
    """Run retrieval + streaming generation and return SSE stream."""

    async def event_stream() -> AsyncGenerator[str, None]:
        t_total_start = time.perf_counter()

        # ── Retrieve ──────────────────────────────────────────────────────────
        try:
            chunks, latency = await retriever.retrieve(body.query)
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'text': f'Retrieval failed: {exc}'})}\n\n"
            return

        sources = _build_sources(chunks)

        # Yield sources metadata early so UI can render cards
        yield f"data: {json.dumps({'type': 'sources', 'sources': [s.model_dump() for s in sources]})}\n\n"

        # ── Stream generation ─────────────────────────────────────────────────
        generate_ms = 0.0
        answer_parts: list[str] = []

        async for token in _generator.generate(body.query, chunks):
            if token.startswith("\n\n[DONE_META]"):
                meta_json = token.replace("\n\n[DONE_META]", "")
                try:
                    meta = json.loads(meta_json)
                    generate_ms = meta.get("generate_ms", 0.0)
                except Exception:
                    pass
                break
            answer_parts.append(token)
            yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"

        total_ms = (time.perf_counter() - t_total_start) * 1000
        latency["generate_ms"] = generate_ms
        latency["total_ms"] = total_ms

        # ── Log latency ───────────────────────────────────────────────────────
        record_latency(
            query_hash=_query_hash(body.query),
            query_preview=body.query[:100],
            embed_ms=latency.get("embed_ms", 0),
            retrieve_ms=latency.get("retrieve_ms", 0),
            rerank_ms=latency.get("rerank_ms", 0),
            generate_ms=generate_ms,
        )

        # ── Final frame ───────────────────────────────────────────────────────
        final_payload = QueryResponse(
            query=body.query,
            answer="".join(answer_parts),
            sources=sources,
            latency=LatencyBreakdown(**{k: v for k, v in latency.items() if k in LatencyBreakdown.model_fields}),
        )
        yield f"data: {json.dumps({'type': 'done', 'payload': final_payload.model_dump()})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
