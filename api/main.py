"""
api/main.py
FastAPI application entry point.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import ingest, query, evaluate
from src.evaluation.profiler import init_db
from src.tracing import configure_langsmith


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────────
    configure_langsmith()
    init_db()
    yield
    # ── Shutdown (nothing to clean up for in-memory state) ────────────────────


app = FastAPI(
    title="Multi-Modal RAG API",
    description=(
        "Production-grade RAG system with hybrid retrieval, "
        "cross-encoder reranking, HyDE query expansion, and streaming generation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router, tags=["Ingestion"])
app.include_router(query.router, tags=["Query"])
app.include_router(evaluate.router, tags=["Evaluation"])


@app.get("/health", tags=["Health"])
async def health() -> dict:
    return {"status": "ok"}
