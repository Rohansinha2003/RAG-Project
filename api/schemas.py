"""
api/schemas.py
Pydantic models for all API request/response payloads.
"""
from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


# ── /ingest ───────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    status: str
    source_file: str
    text_chunks: int
    image_captions: int
    table_rows: int
    duration_seconds: float


# ── /query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    stream: bool = Field(default=True)


class ChunkSource(BaseModel):
    chunk_id: str
    source_file: str
    page_number: int
    chunk_type: str
    text_preview: str
    rerank_score: Optional[float] = None
    rrf_score: Optional[float] = None
    image_b64: Optional[str] = None


class LatencyBreakdown(BaseModel):
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0


class QueryResponse(BaseModel):
    """Returned as final JSON when stream=False, or as last SSE frame."""
    query: str
    answer: str
    sources: list[ChunkSource]
    latency: LatencyBreakdown


# ── /evaluate ─────────────────────────────────────────────────────────────────

class RAGAsScores(BaseModel):
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_recall: Optional[float] = None
    context_precision: Optional[float] = None


class AblationRow(BaseModel):
    chunk_size: int
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_recall: Optional[float] = None
    context_precision: Optional[float] = None


class EvaluateResponse(BaseModel):
    ragas_scores: RAGAsScores
    ablation: list[AblationRow]
    recent_latency: list[dict[str, Any]]
