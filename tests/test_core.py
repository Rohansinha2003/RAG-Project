"""
tests/test_fusion.py — Unit tests for RRF fusion math.
tests/test_cache.py  — Unit tests for embedding cache.
tests/test_profiler.py — Unit tests for SQLite latency logging.
"""
# ── Imports ────────────────────────────────────────────────────────────────────
import asyncio
import os
import tempfile
import pytest

# ── RRF Fusion tests ──────────────────────────────────────────────────────────

from src.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_single_list():
    ranked = [
        {"doc_id": "a", "rank": 1, "text": "doc a", "score": 0.9},
        {"doc_id": "b", "rank": 2, "text": "doc b", "score": 0.8},
    ]
    result = reciprocal_rank_fusion(ranked, k=60)
    assert result[0]["doc_id"] == "a"
    assert result[1]["doc_id"] == "b"
    assert result[0]["rrf_score"] > result[1]["rrf_score"]


def test_rrf_two_lists_boosts_overlap():
    list1 = [
        {"doc_id": "a", "rank": 1, "text": "doc a"},
        {"doc_id": "b", "rank": 2, "text": "doc b"},
    ]
    list2 = [
        {"doc_id": "b", "rank": 1, "text": "doc b"},
        {"doc_id": "c", "rank": 2, "text": "doc c"},
    ]
    result = reciprocal_rank_fusion(list1, list2, k=60)
    # "b" appears in both lists so should rank higher than "a" or "c"
    doc_ids = [r["doc_id"] for r in result]
    assert doc_ids[0] == "b"


def test_rrf_empty_lists():
    result = reciprocal_rank_fusion([], k=60)
    assert result == []


def test_rrf_k_effect():
    ranked = [{"doc_id": "x", "rank": 1, "text": "x"}]
    r_small_k = reciprocal_rank_fusion(ranked, k=1)
    r_large_k = reciprocal_rank_fusion(ranked, k=1000)
    assert r_small_k[0]["rrf_score"] > r_large_k[0]["rrf_score"]


# ── Embedding cache tests ─────────────────────────────────────────────────────

from src.cache import EmbeddingCache


def test_cache_set_get_sync():
    cache = EmbeddingCache()
    cache.set_sync("hello world", [0.1, 0.2, 0.3])
    result = cache.get_sync("hello world")
    assert result == [0.1, 0.2, 0.3]


def test_cache_miss_returns_none():
    cache = EmbeddingCache()
    assert cache.get_sync("not_in_cache") is None


def test_cache_different_texts_different_keys():
    cache = EmbeddingCache()
    cache.set_sync("foo", [1.0])
    cache.set_sync("bar", [2.0])
    assert cache.get_sync("foo") == [1.0]
    assert cache.get_sync("bar") == [2.0]


def test_cache_async():
    async def _run():
        cache = EmbeddingCache()
        await cache.set("async text", [0.5, 0.6])
        result = await cache.get("async text")
        assert result == [0.5, 0.6]

    asyncio.run(_run())


def test_cache_len():
    cache = EmbeddingCache()
    cache.set_sync("a", [1.0])
    cache.set_sync("b", [2.0])
    assert len(cache) == 2


# ── SQLite profiler tests ─────────────────────────────────────────────────────

def test_profiler_record_and_fetch(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test_rag.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_path)

    # Clear lru_cache to pick up env change
    from src.config import get_settings
    get_settings.cache_clear()

    from src.evaluation.profiler import init_db, record_latency, get_latest_latency

    init_db()
    record_latency(
        query_hash="abc123",
        query_preview="test query",
        embed_ms=10.0,
        retrieve_ms=50.0,
        rerank_ms=20.0,
        generate_ms=200.0,
    )

    rows = get_latest_latency(n=5)
    assert len(rows) == 1
    assert rows[0]["query_hash"] == "abc123"
    assert rows[0]["total_ms"] == pytest.approx(280.0, abs=1.0)


def test_profiler_ablation_record(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test_ablation.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_path)

    from src.config import get_settings
    get_settings.cache_clear()

    from src.evaluation.profiler import init_db, record_ablation, get_ablation_results

    init_db()
    record_ablation(
        chunk_size=512,
        faithfulness=0.85,
        answer_relevancy=0.82,
        context_recall=0.78,
        context_precision=0.90,
    )

    rows = get_ablation_results()
    assert len(rows) == 1
    assert rows[0]["chunk_size"] == 512
    assert rows[0]["faithfulness"] == pytest.approx(0.85)
