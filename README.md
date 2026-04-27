# Multi-Modal RAG System

A production-grade **Multi-Modal Retrieval-Augmented Generation** system built on Python 3.11 / Mac M2.

## Architecture

```
PDF → unstructured.io parser → text / table / image blocks
                                      ↓
                          Semantic chunking (LlamaIndex)
                          GPT-4o Vision image captioning
                                      ↓
                          ChromaDB (3 collections)
                          BM25 index (rank_bm25)
                                      ↓
Query → HyDE expansion → Concurrent retrieval (asyncio.gather)
                       → BM25 + Vector search → RRF fusion (k=60)
                       → Cross-encoder reranking (top-5)
                                      ↓
                       GPT-4o streaming (or Ollama Llama 3 Metal fallback)
                                      ↓
                       FastAPI SSE → Streamlit UI
```

## Project Structure

```
RAG-Project/
├── .env.example          # Copy to .env and fill API keys
├── requirements.txt
├── src/
│   ├── config.py         # Pydantic settings
│   ├── cache.py          # SHA256 in-memory embedding cache
│   ├── tracing.py        # LangSmith callback setup
│   ├── ingestion/
│   │   ├── parser.py     # unstructured.io PDF parser
│   │   ├── captioner.py  # GPT-4o Vision image captioner
│   │   ├── chunker.py    # LlamaIndex SemanticSplitterNodeParser
│   │   └── store.py      # ChromaDB write (3 collections)
│   ├── retrieval/
│   │   ├── bm25_retriever.py
│   │   ├── vector_retriever.py
│   │   ├── fusion.py     # Reciprocal Rank Fusion
│   │   ├── reranker.py   # cross-encoder/ms-marco-MiniLM-L-6-v2
│   │   ├── hyde.py       # HyDE query expansion
│   │   └── retriever.py  # Orchestrator (async)
│   ├── generation/
│   │   ├── prompts.py    # Citation-enforcing system prompt
│   │   └── generator.py  # GPT-4o / Ollama streaming
│   └── evaluation/
│       ├── profiler.py   # SQLite latency + ablation logging
│       ├── synthetic.py  # RAGAs test set generator
│       └── ragas_eval.py # RAGAs metrics + ablation runner
├── api/
│   ├── main.py           # FastAPI app
│   ├── dependencies.py   # Singletons (store, retriever)
│   ├── schemas.py        # Pydantic models
│   └── routes/
│       ├── ingest.py     # POST /ingest
│       ├── query.py      # POST /query (SSE streaming)
│       └── evaluate.py   # GET /evaluate
├── ui/
│   └── app.py            # Streamlit frontend
└── tests/
    └── test_core.py      # Unit tests (RRF, cache, profiler)
```

## Quick Start

### 1. Prerequisites

```bash
# Mac M2 — install system dependencies
brew install poppler tesseract libmagic

# Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt

# For Mac M2 Metal acceleration with torch
PYTORCH_ENABLE_MPS_FALLBACK=1 pip install torch==2.3.0
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY and LANGCHAIN_API_KEY
```

### 4. (Optional) Run Ollama for Local Fallback

```bash
brew install ollama
ollama pull llama3:8b
ollama serve
```

### 5. Start the FastAPI Backend

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Start the Streamlit UI

```bash
streamlit run ui/app.py
```

Open http://localhost:8501 in your browser.

### 7. Run Unit Tests

```bash
pytest tests/ -v
```

## API Reference

### `POST /ingest`
Upload a PDF for ingestion.
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@your_document.pdf"
```

### `POST /query`
Submit a query (returns SSE stream).
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main finding?", "stream": true}'
```

### `GET /evaluate`
Get RAGAs scores and latency stats.
```bash
curl http://localhost:8000/evaluate
```

## Evaluation

Metrics tracked via RAGAs:
| Metric | Description |
|---|---|
| **Faithfulness** | Are claims grounded in retrieved context? |
| **Answer Relevancy** | Is the answer relevant to the query? |
| **Context Recall** | Does context cover the ground truth? |
| **Context Precision** | What fraction of context is relevant? |

Chunk-size ablation (256 / 512 / 1024 tokens) results are stored in `db/rag_metrics.db`.

## Tech Stack

| Component | Technology |
|---|---|
| PDF Parsing | `unstructured[pdf,image]` |
| Image Captioning | GPT-4o Vision |
| Semantic Chunking | LlamaIndex `SemanticSplitterNodeParser` |
| Vector Store | ChromaDB (persistent) |
| Embeddings | OpenAI `text-embedding-3-small` |
| BM25 | `rank-bm25` |
| Fusion | Reciprocal Rank Fusion (k=60) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Query Expansion | HyDE (GPT-4o) |
| Generation | GPT-4o (primary) / Ollama Llama 3 8B Metal (fallback) |
| Evaluation | RAGAs |
| API | FastAPI + SSE |
| UI | Streamlit + Plotly |
| Tracing | LangSmith |
| Profiling | SQLite |
| Cache | In-memory SHA256 dict |
