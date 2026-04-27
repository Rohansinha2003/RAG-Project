"""
api/routes/evaluate.py

GET /evaluate
Returns the latest RAGAs scores and ablation results from SQLite.
Triggers a fresh evaluation run if no scores exist yet.
"""
from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException

from api.schemas import AblationRow, EvaluateResponse, RAGAsScores
from api.dependencies import get_retriever, get_store
from src.evaluation.profiler import get_ablation_results, get_latest_latency
from src.evaluation.synthetic import load_synthetic_dataset

router = APIRouter()


@router.get("/evaluate", response_model=EvaluateResponse)
async def evaluate(
    force_run: bool = False,
    store=Depends(get_store),
    retriever=Depends(get_retriever),
) -> EvaluateResponse:
    """Return latest RAGAs evaluation scores and latency stats."""
    ablation_rows = get_ablation_results()
    
    if force_run or not ablation_rows:
        # 1. Load latest text blocks
        from src.config import get_settings
        from src.ingestion.parser import TextBlock, BoundingBox
        import json
        import asyncio
        from src.evaluation.synthetic import generate_synthetic_dataset
        from src.evaluation.ragas_eval import run_ablation
        from src.generation.generator import StreamingGenerator
        
        settings = get_settings()
        blocks_files = list(Path(settings.extracted_dir).glob("*_blocks.json"))
        if blocks_files:
            latest_blocks_file = max(blocks_files, key=lambda p: p.stat().st_mtime)
            with open(latest_blocks_file) as f:
                raw_blocks = json.load(f)
            text_blocks = [
                TextBlock(
                    text=b["text"],
                    page_number=b["page_number"],
                    source_file=b["source_file"],
                    bbox=BoundingBox(**b["bbox"]),
                    element_type=b["element_type"]
                ) for b in raw_blocks
            ]
            
            # 2. Load or generate synthetic QA
            qa_pairs = load_synthetic_dataset()
            if not qa_pairs:
                # Use a small subset for quick ablation if needed, or all
                qa_pairs = generate_synthetic_dataset(raw_blocks[:50], n_questions=10)
            
            # 3. Define sync generator for Ragas
            generator = StreamingGenerator()
            def sync_generator_fn(query, chunks):
                async def _get_ans():
                    ans = []
                    async for t in generator.generate(query, chunks):
                        if not t.startswith("\n\n[DONE_META]"):
                            ans.append(t)
                    return "".join(ans)
                return asyncio.run(_get_ans())
            
            # 4. Run ablation
            ablation_rows = run_ablation(
                text_blocks, store, retriever, sync_generator_fn, qa_pairs
            )

    recent_latency = get_latest_latency(n=20)
    best_scores = RAGAsScores()
    if ablation_rows:
        ref = next((r for r in ablation_rows if r["chunk_size"] == 512), ablation_rows[0])
        best_scores = RAGAsScores(
            faithfulness=ref.get("faithfulness"),
            answer_relevancy=ref.get("answer_relevancy"),
            context_recall=ref.get("context_recall"),
            context_precision=ref.get("context_precision"),
        )

    return EvaluateResponse(
        ragas_scores=best_scores,
        ablation=[AblationRow(**r) for r in ablation_rows],
        recent_latency=recent_latency,
    )
