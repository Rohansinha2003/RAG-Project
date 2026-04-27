"""
src/ingestion/chunker.py

Semantic chunking of text blocks using LlamaIndex's SemanticSplitterNodeParser.
Breakpoint percentile threshold = 85 (configurable via settings).
"""
from __future__ import annotations

from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.openai import OpenAIEmbedding

from src.config import get_settings
from src.ingestion.parser import TextBlock


class SemanticChunker:
    """
    Wraps LlamaIndex SemanticSplitterNodeParser.
    Takes a list of TextBlock → returns a list of chunk dicts with metadata.
    """

    def __init__(self, chunk_size_override: int | None = None) -> None:
        self.settings = get_settings()

        provider = self.settings.llm_provider.lower()
        if provider == "lm_studio":
            embed_model = OpenAIEmbedding(
                model=self.settings.lm_studio_embed_model,
                api_key="lm-studio",
                api_base=self.settings.lm_studio_base_url,
            )
        else:
            embed_model = OpenAIEmbedding(
                model=self.settings.openai_embed_model,
                api_key=self.settings.openai_api_key,
            )

        self._splitter = SemanticSplitterNodeParser(
            embed_model=embed_model,
            breakpoint_percentile_threshold=self.settings.semantic_breakpoint_percentile,
        )

    def chunk(self, text_blocks: list[TextBlock]) -> list[dict[str, Any]]:
        """
        Returns list of chunk dicts:
        {
            "text": str,
            "page_number": int,
            "source_file": str,
            "chunk_type": "text",
            "bbox": dict,
            "chunk_id": str,
        }
        """
        # Build LlamaIndex Documents from text blocks
        documents: list[Document] = []
        for i, block in enumerate(text_blocks):
            doc = Document(
                text=block.text,
                metadata={
                    "page_number": block.page_number,
                    "source_file": block.source_file,
                    "chunk_type": "text",
                    "bbox": block.bbox.to_dict(),
                    "block_index": i,
                },
            )
            documents.append(doc)

        # Run semantic splitting
        nodes = self._splitter.get_nodes_from_documents(documents)

        chunks: list[dict[str, Any]] = []
        for node in nodes:
            meta = node.metadata or {}
            chunk = {
                "text": node.get_content(),
                "page_number": meta.get("page_number", 0),
                "source_file": meta.get("source_file", ""),
                "chunk_type": "text",
                "bbox": meta.get("bbox", {}),
                "chunk_id": node.node_id,
            }
            chunks.append(chunk)

        return chunks

    def chunk_fixed(self, text_blocks: list[TextBlock], token_size: int) -> list[dict[str, Any]]:
        """
        Fixed-size chunking (for ablation studies: 256 / 512 / 1024 tokens).
        Uses tiktoken for token counting.
        """
        import tiktoken

        enc = tiktoken.encoding_for_model("gpt-4o")
        chunks: list[dict[str, Any]] = []

        for block in text_blocks:
            tokens = enc.encode(block.text)
            for i in range(0, len(tokens), token_size):
                chunk_tokens = tokens[i : i + token_size]
                chunk_text = enc.decode(chunk_tokens)
                chunks.append(
                    {
                        "text": chunk_text,
                        "page_number": block.page_number,
                        "source_file": block.source_file,
                        "chunk_type": "text",
                        "bbox": block.bbox.to_dict(),
                        "chunk_id": f"{block.source_file}_p{block.page_number}_t{i}",
                    }
                )

        return chunks
