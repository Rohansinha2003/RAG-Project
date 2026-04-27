"""
src/evaluation/profiler.py

SQLite-backed latency logging and chunk-size ablation store.

Tables:
  latency_log     — per-query timing breakdown
  ablation_results — RAGAs scores per chunk-size setting
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from src.config import get_settings


def _get_conn() -> sqlite3.Connection:
    db_path = get_settings().sqlite_db_path
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist."""
    with _get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS latency_log (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                query_hash      TEXT NOT NULL,
                query_preview   TEXT,
                embed_ms        REAL DEFAULT 0,
                retrieve_ms     REAL DEFAULT 0,
                rerank_ms       REAL DEFAULT 0,
                generate_ms     REAL DEFAULT 0,
                total_ms        REAL DEFAULT 0,
                timestamp       TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS ablation_results (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_size          INTEGER NOT NULL,
                faithfulness        REAL,
                answer_relevancy    REAL,
                context_recall      REAL,
                context_precision   REAL,
                timestamp           TEXT DEFAULT (datetime('now'))
            );
            """
        )


def record_latency(
    query_hash: str,
    query_preview: str,
    embed_ms: float = 0,
    retrieve_ms: float = 0,
    rerank_ms: float = 0,
    generate_ms: float = 0,
) -> None:
    total = embed_ms + retrieve_ms + rerank_ms + generate_ms
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO latency_log
              (query_hash, query_preview, embed_ms, retrieve_ms, rerank_ms, generate_ms, total_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (query_hash, query_preview, embed_ms, retrieve_ms, rerank_ms, generate_ms, total),
        )
        conn.commit()


def get_latest_latency(n: int = 10) -> list[dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM latency_log ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
    return [dict(r) for r in rows]


def record_ablation(
    chunk_size: int,
    faithfulness: float,
    answer_relevancy: float,
    context_recall: float,
    context_precision: float,
) -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO ablation_results
              (chunk_size, faithfulness, answer_relevancy, context_recall, context_precision)
            VALUES (?, ?, ?, ?, ?)
            """,
            (chunk_size, faithfulness, answer_relevancy, context_recall, context_precision),
        )
        conn.commit()


def get_ablation_results() -> list[dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM ablation_results ORDER BY chunk_size"
        ).fetchall()
    return [dict(r) for r in rows]
