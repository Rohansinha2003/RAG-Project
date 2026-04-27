"""
src/evaluation/synthetic.py

Auto-generate a synthetic Q&A test set from ingested documents
using RAGAs TestsetGenerator.
Saves to data/synthetic_qa.json for use in ragas_eval.py.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import get_settings


def generate_synthetic_dataset(
    text_chunks: list[dict[str, Any]],
    n_questions: int = 20,
    output_path: str | None = None,
) -> list[dict[str, Any]]:
    """
    Generate a synthetic Q&A dataset from text chunks using RAGAs.

    Args:
        text_chunks  : list of chunk dicts (must have "text" key)
        n_questions  : how many Q&A pairs to generate
        output_path  : where to save the JSON (default: data/synthetic_qa.json)

    Returns:
        List of {"question": ..., "ground_truth": ...} dicts
    """
    from langchain_core.documents import Document as LCDocument
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.testset import TestsetGenerator
    from ragas.testset.evolutions import simple, reasoning, multi_context

    settings = get_settings()

    if output_path is None:
        output_path = str(Path(settings.upload_dir).parent / "synthetic_qa.json")

    # Convert chunks to LangChain Documents
    lc_docs = [
        LCDocument(
            page_content=c["text"],
            metadata={
                "source": c.get("source_file", ""),
                "page": c.get("page_number", 0),
            },
        )
        for c in text_chunks
        if c.get("text", "").strip()
    ]

    if not lc_docs:
        return []

    generator_llm = ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
    )
    critic_llm = ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
    )
    embeddings = OpenAIEmbeddings(
        model=settings.openai_embed_model,
        api_key=settings.openai_api_key,
    )

    generator = TestsetGenerator.from_langchain(
        generator_llm=generator_llm,
        critic_llm=critic_llm,
        embeddings=embeddings,
    )

    testset = generator.generate_with_langchain_docs(
        lc_docs,
        test_size=n_questions,
        distributions={simple: 0.5, reasoning: 0.25, multi_context: 0.25},
    )

    qa_pairs = [
        {
            "question": row["question"],
            "ground_truth": row["ground_truth"],
        }
        for row in testset.to_pandas().to_dict("records")
    ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(qa_pairs, f, indent=2)

    return qa_pairs


def load_synthetic_dataset(path: str | None = None) -> list[dict[str, Any]]:
    settings = get_settings()
    if path is None:
        path = str(Path(settings.upload_dir).parent / "synthetic_qa.json")
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return []
