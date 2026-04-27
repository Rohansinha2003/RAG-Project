"""
api/routes/ingest.py

POST /ingest
Accepts a PDF upload, runs the full ingestion pipeline, returns chunk counts.
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from api.schemas import IngestResponse
from api.dependencies import get_store, get_retriever
from src.config import get_settings
from src.ingestion.captioner import ImageCaptioner
from src.ingestion.chunker import SemanticChunker
from src.ingestion.parser import PDFParser
from src.ingestion.store import ChromaStore
from src.retrieval.retriever import HybridRetriever

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    store: ChromaStore = Depends(get_store),
    retriever: HybridRetriever = Depends(get_retriever),
) -> IngestResponse:
    """Upload a PDF and ingest it into the vector store."""
    settings = get_settings()
    t_start = time.perf_counter()

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Save upload
    upload_path = Path(settings.upload_dir) / file.filename
    content = await file.read()
    upload_path.write_bytes(content)

    try:
        # ── Parse ─────────────────────────────────────────────────────────────
        parser = PDFParser(extract_images=True)
        text_blocks, table_blocks, image_blocks = parser.parse(upload_path)

        # Save text blocks for ablation later
        import json
        from dataclasses import asdict
        blocks_path = Path(settings.extracted_dir) / f"{file.filename}_blocks.json"
        with open(blocks_path, "w") as f:
            json.dump([asdict(b) for b in text_blocks], f)

        # ── Chunk text semantically ────────────────────────────────────────────
        chunker = SemanticChunker()
        text_chunks = chunker.chunk(text_blocks)

        # ── Caption images ────────────────────────────────────────────────────
        captioner = ImageCaptioner()
        captions: list[dict] = []
        for img_block, caption in zip(image_blocks, captioner.caption_all(image_blocks)):
            captions.append(
                {
                    "text": caption,
                    "page_number": img_block.page_number,
                    "source_file": img_block.source_file,
                    "chunk_type": "image",
                    "bbox": img_block.bbox.to_dict(),
                    "chunk_id": f"{img_block.source_file}_img_p{img_block.page_number}_{id(img_block)}",
                    "image_b64": img_block.image_b64,
                }
            )

        # ── Prepare table chunks ───────────────────────────────────────────────
        table_chunks = [
            {
                "text": tb.text,
                "page_number": tb.page_number,
                "source_file": tb.source_file,
                "chunk_type": "table",
                "bbox": tb.bbox.to_dict(),
                "chunk_id": f"{tb.source_file}_table_p{tb.page_number}_{i}",
            }
            for i, tb in enumerate(table_blocks)
        ]

        # ── Store in ChromaDB ─────────────────────────────────────────────────
        n_text = store.upsert_text_chunks(text_chunks)
        n_img = store.upsert_image_captions(captions)
        n_tbl = store.upsert_table_rows(table_chunks)

        # ── Rebuild BM25 indexes ──────────────────────────────────────────────
        retriever.rebuild_bm25_indexes()

        duration = time.perf_counter() - t_start

        return IngestResponse(
            status="ok",
            source_file=file.filename,
            text_chunks=n_text,
            image_captions=n_img,
            table_rows=n_tbl,
            duration_seconds=round(duration, 2),
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
