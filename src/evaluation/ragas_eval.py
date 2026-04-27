"""
src/evaluation/ragas_eval.py

Run RAGAs evaluation metrics (faithfulness, answer_relevancy,
context_recall, context_precision) on a synthetic Q&A test set.

Also runs chunk-size ablation: re-ingests with 256/512/1024 token chunks
and computes metrics for each, storing results in SQLite via profiler.py.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.evaluation.profiler import get_ablation_results, record_ablation


def run_ragas_evaluation(
    qa_pairs: list[dict[str, Any]],
    retriever,  # HybridRetriever instance
    generator_fn,  # sync function(query, chunks) -> answer str
) -> dict[str, float]:
    """
    Evaluate RAGAs metrics on provided Q&A pairs.

    Returns:
        {
            "faithfulness": float,
            "answer_relevancy": float,
            "context_recall": float,
            "context_precision": float,
        }
    """
    import asyncio
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    settings = get_settings()

    questions, answers, contexts, ground_truths = [], [], [], []

    for qa in qa_pairs:
        question = qa["question"]
        ground_truth = qa.get("ground_truth", "")

        # Retrieve context
        chunks, _ = asyncio.run(retriever.retrieve(question))
        context_texts = [c["text"] for c in chunks]

        # Generate answer
        answer = generator_fn(question, chunks)

        questions.append(question)
        answers.append(answer)
        contexts.append(context_texts)
        ground_truths.append(ground_truth)

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    llm = ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
    )
    embeddings = OpenAIEmbeddings(
        model=settings.openai_embed_model,
        api_key=settings.openai_api_key,
    )

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    scores = {
        "faithfulness": float(result["faithfulness"]),
        "answer_relevancy": float(result["answer_relevancy"]),
        "context_recall": float(result["context_recall"]),
        "context_precision": float(result["context_precision"]),
    }
    return scores


def run_ablation(
    text_blocks: list[Any],
    store,           # ChromaStore instance
    retriever,       # HybridRetriever instance
    generator_fn,    # sync(query, chunks) -> str
    qa_pairs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Run chunk-size ablation (256 / 512 / 1024 tokens).
    For each size: re-chunk → re-store → evaluate → persist to SQLite.
    Returns ablation results list.
    """
    from src.ingestion.chunker import SemanticChunker

    chunker = SemanticChunker()
    existing = {r["chunk_size"] for r in get_ablation_results()}

    for token_size in [256, 512, 1024]:
        if token_size in existing:
            continue  # Skip already-computed sizes

        chunks = chunker.chunk_fixed(text_blocks, token_size)
        store.upsert_text_chunks(chunks)
        retriever.rebuild_bm25_indexes()

        scores = run_ragas_evaluation(qa_pairs, retriever, generator_fn)
        record_ablation(
            chunk_size=token_size,
            faithfulness=scores["faithfulness"],
            answer_relevancy=scores["answer_relevancy"],
            context_recall=scores["context_recall"],
            context_precision=scores["context_precision"],
        )

    return get_ablation_results()
