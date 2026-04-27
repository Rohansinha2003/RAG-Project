"""
ui/app.py

Streamlit Multi-Modal RAG Frontend
──────────────────────────────────
Features:
  • PDF upload → /ingest with live progress
  • Query input → SSE streaming from /query
  • Retrieved chunk cards (page number, source, type badge, image preview)
  • Live latency waterfall chart (Plotly)
  • Faithfulness score badge (from /evaluate)
  • Dark mode premium design with Inter font
"""
from __future__ import annotations

import base64
import json
import time
from io import BytesIO
from typing import Any

import plotly.graph_objects as go
import requests
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Modal RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    /* Dark background */
    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
        color: #e6edf3;
    }

    /* Main header */
    .rag-header {
        text-align: center;
        padding: 2rem 0 1rem;
    }
    .rag-header h1 {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #58a6ff, #bc8cff, #f78166);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .rag-header p {
        color: #8b949e;
        font-size: 1.05rem;
        font-weight: 300;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
        border-right: 1px solid #21262d;
    }
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: #58a6ff;
        font-weight: 600;
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    /* Chunk cards */
    .chunk-card {
        background: linear-gradient(135deg, #161b22, #1c2128);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        transition: border-color 0.2s, transform 0.2s;
    }
    .chunk-card:hover {
        border-color: #58a6ff;
        transform: translateY(-2px);
    }
    .chunk-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 20px;
        margin-right: 6px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-text   { background: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb; }
    .badge-image  { background: #3d1f7033; color: #bc8cff; border: 1px solid #6e40c9; }
    .badge-table  { background: #1a7f3733; color: #3fb950; border: 1px solid #238636; }
    .chunk-source { color: #8b949e; font-size: 0.82rem; margin-top: 0.4rem; }
    .chunk-text   { color: #c9d1d9; font-size: 0.9rem; line-height: 1.5; margin-top: 0.6rem; }

    /* Score badge */
    .score-badge {
        display: inline-block;
        font-size: 1.4rem;
        font-weight: 700;
        padding: 0.4rem 1.2rem;
        border-radius: 30px;
        margin: 0.5rem 0;
    }
    .score-high   { background: #1a7f3733; color: #3fb950; border: 2px solid #238636; }
    .score-medium { background: #9e6a0333; color: #d29922; border: 2px solid #9e6a03; }
    .score-low    { background: #b6272733; color: #f85149; border: 2px solid #b62728; }

    /* Answer streaming box */
    .answer-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        font-size: 0.95rem;
        line-height: 1.7;
        color: #e6edf3;
        min-height: 120px;
    }

    /* Query input */
    .stTextArea textarea {
        background: #161b22 !important;
        color: #e6edf3 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #1f6feb, #388bfd);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0.5rem 1.5rem;
        transition: opacity 0.2s, transform 0.2s;
    }
    .stButton > button:hover {
        opacity: 0.85;
        transform: translateY(-1px);
    }

    /* Divider */
    hr { border-color: #21262d; }

    /* Metric tiles */
    [data-testid="metric-container"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Helper functions ───────────────────────────────────────────────────────────

def get_faithfulness_badge(score: float | None) -> str:
    if score is None:
        return '<span class="score-badge score-medium">N/A</span>'
    if score >= 0.75:
        cls = "score-high"
    elif score >= 0.5:
        cls = "score-medium"
    else:
        cls = "score-low"
    return f'<span class="score-badge {cls}">{score:.2f}</span>'


def chunk_type_badge(chunk_type: str) -> str:
    mapping = {
        "text": ("badge-text", "📝 Text"),
        "image": ("badge-image", "🖼 Image"),
        "table": ("badge-table", "📊 Table"),
    }
    cls, label = mapping.get(chunk_type, ("badge-text", chunk_type))
    return f'<span class="chunk-badge {cls}">{label}</span>'


def render_chunk_card(chunk: dict, idx: int) -> None:
    badge = chunk_type_badge(chunk.get("chunk_type", "text"))
    source = chunk.get("source_file", "unknown")
    page = chunk.get("page_number", "?")
    preview = chunk.get("text_preview", "")
    rerank = chunk.get("rerank_score")
    image_b64 = chunk.get("image_b64")
    score_str = f" · Score: {rerank:.3f}" if rerank is not None else ""

    img_html = ""
    if image_b64:
        img_html = f'<img src="data:image/png;base64,{image_b64}" style="width:100%; border-radius:8px; margin-top:10px; border:1px solid #30363d;">'

    st.markdown(
        f"""
        <div class="chunk-card">
            {badge}
            <span class="chunk-source">📄 {source}  ·  Page {page}{score_str}</span>
            <div class="chunk-text">{preview}…</div>
            {img_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_waterfall(latency: dict) -> go.Figure:
    stages = ["Embed", "Retrieve", "Rerank", "Generate"]
    keys = ["embed_ms", "retrieve_ms", "rerank_ms", "generate_ms"]
    values = [latency.get(k, 0) for k in keys]
    colors = ["#58a6ff", "#bc8cff", "#f78166", "#3fb950"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=stages,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.0f} ms" for v in values],
            textposition="outside",
            textfont=dict(color="#e6edf3", size=12),
        )
    )
    fig.update_layout(
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
        xaxis=dict(
            title="Milliseconds",
            gridcolor="#21262d",
            showgrid=True,
            zeroline=False,
        ),
        yaxis=dict(gridcolor="#21262d"),
        margin=dict(l=0, r=60, t=10, b=10),
        height=200,
        showlegend=False,
    )
    return fig


def stream_query(query_text: str):
    """Call /query SSE endpoint and yield parsed events."""
    try:
        with requests.get(
            f"{API_BASE}/query",
            json={"query": query_text, "stream": True},
            stream=True,
            timeout=120,
        ) as resp:
            # Fall back to POST if GET with body is not supported
            pass
    except Exception:
        pass

    with requests.post(
        f"{API_BASE}/query",
        json={"query": query_text, "stream": True},
        stream=True,
        timeout=120,
        headers={"Accept": "text/event-stream"},
    ) as resp:
        for line in resp.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if decoded.startswith("data: "):
                try:
                    yield json.loads(decoded[6:])
                except json.JSONDecodeError:
                    continue


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚡ Multi-Modal RAG")
    st.markdown("---")

    st.markdown("## 📥 Ingest Documents")
    uploaded_file = st.file_uploader(
        "Upload a PDF", type=["pdf"], help="PDF will be parsed, chunked, and indexed."
    )
    if uploaded_file and st.button("🚀 Ingest PDF", use_container_width=True):
        with st.spinner(f"Ingesting **{uploaded_file.name}**…"):
            try:
                resp = requests.post(
                    f"{API_BASE}/ingest",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                    timeout=300,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(
                        f"✅ Ingested **{data['source_file']}**\n\n"
                        f"- 📝 Text chunks: **{data['text_chunks']}**\n"
                        f"- 🖼 Image captions: **{data['image_captions']}**\n"
                        f"- 📊 Table rows: **{data['table_rows']}**\n"
                        f"- ⏱ Time: **{data['duration_seconds']}s**"
                    )
                else:
                    st.error(f"Ingestion failed: {resp.text}")
            except Exception as exc:
                st.error(f"Cannot reach API: {exc}")

    st.markdown("---")

    st.markdown("## 📊 RAGAs Evaluation")
    if st.button("🔍 Load Scores", use_container_width=True):
        try:
            ev = requests.get(f"{API_BASE}/evaluate", timeout=30).json()
            scores = ev.get("ragas_scores", {})
            faith = scores.get("faithfulness")
            st.markdown(
                f"**Faithfulness** {get_faithfulness_badge(faith)}",
                unsafe_allow_html=True,
            )
            if scores.get("answer_relevancy") is not None:
                st.metric("Answer Relevancy", f"{scores['answer_relevancy']:.3f}")
            if scores.get("context_recall") is not None:
                st.metric("Context Recall", f"{scores['context_recall']:.3f}")
            if scores.get("context_precision") is not None:
                st.metric("Context Precision", f"{scores['context_precision']:.3f}")

            ablation = ev.get("ablation", [])
            if ablation:
                st.markdown("**Chunk Ablation**")
                for row in ablation:
                    st.markdown(
                        f"`{row['chunk_size']} tok` → Faith: `{row.get('faithfulness', 'N/A')}`"
                    )
        except Exception as exc:
            st.warning(f"No scores yet ({exc}). Ingest a document and run /evaluate.")

    st.markdown("---")
    st.markdown(
        "<small style='color:#8b949e'>Model: GPT-4o + cross-encoder/ms-marco-MiniLM-L-6-v2<br>"
        "Embeddings: text-embedding-3-small<br>"
        "Vector DB: ChromaDB  ·  BM25 + RRF + HyDE</small>",
        unsafe_allow_html=True,
    )


# ── Main panel ─────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="rag-header">
        <h1>🧠 Multi-Modal RAG</h1>
        <p>Hybrid retrieval · Cross-encoder reranking · Streaming generation with citations</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Query input
query_text = st.text_area(
    "Ask a question about your documents",
    placeholder="e.g. What are the key findings in the revenue chart on page 5?",
    height=100,
    key="query_input",
)

col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    run_query = st.button("🔍 Ask", use_container_width=True, type="primary")
with col2:
    clear = st.button("🗑 Clear", use_container_width=True)

if clear:
    st.session_state.pop("last_answer", None)
    st.session_state.pop("last_sources", None)
    st.session_state.pop("last_latency", None)
    st.rerun()

# ── Query execution ────────────────────────────────────────────────────────────

if run_query and query_text.strip():
    st.markdown("---")
    col_answer, col_chunks = st.columns([3, 2])

    with col_answer:
        st.markdown("#### 💬 Answer")
        answer_placeholder = st.empty()
        answer_so_far = ""

    with col_chunks:
        st.markdown("#### 🗂 Retrieved Chunks")
        chunks_placeholder = st.empty()

    latency_placeholder = st.empty()

    sources_rendered = False
    final_latency: dict = {}

    try:
        for event in stream_query(query_text):
            etype = event.get("type")

            if etype == "sources":
                sources = event.get("sources", [])
                with chunks_placeholder.container():
                    for i, s in enumerate(sources, 1):
                        render_chunk_card(s, i)
                sources_rendered = True
                st.session_state["last_sources"] = sources

            elif etype == "token":
                answer_so_far += event.get("text", "")
                answer_placeholder.markdown(
                    f'<div class="answer-box">{answer_so_far}</div>',
                    unsafe_allow_html=True,
                )
            
            elif etype == "error":
                st.error(event.get("text", "An unknown error occurred."))
                break

            elif etype == "done":
                payload = event.get("payload", {})
                final_latency = payload.get("latency", {})

                # Render final answer
                final_answer = payload.get("answer", answer_so_far)
                answer_placeholder.markdown(
                    f'<div class="answer-box">{final_answer}</div>',
                    unsafe_allow_html=True,
                )
                st.session_state["last_answer"] = final_answer
                st.session_state["last_latency"] = final_latency

                # Sources (in case they weren't sent yet)
                if not sources_rendered:
                    sources = payload.get("sources", [])
                    with chunks_placeholder.container():
                        for i, s in enumerate(sources, 1):
                            render_chunk_card(s, i)
                    st.session_state["last_sources"] = sources

    except Exception as exc:
        st.error(f"Query failed: {exc}\n\nMake sure the FastAPI server is running: `uvicorn api.main:app --reload`")

    # ── Latency waterfall ──────────────────────────────────────────────────────
    if final_latency:
        with latency_placeholder.container():
            st.markdown("#### ⏱ Latency Breakdown")
            total = final_latency.get("total_ms", 0)
            st.caption(f"Total: **{total:.0f} ms**")
            fig = build_waterfall(final_latency)
            st.plotly_chart(fig, use_container_width=True)

# Show last result if available and not currently querying
elif not run_query and "last_answer" in st.session_state:
    st.markdown("---")
    col_answer, col_chunks = st.columns([3, 2])

    with col_answer:
        st.markdown("#### 💬 Answer")
        st.markdown(
            f'<div class="answer-box">{st.session_state["last_answer"]}</div>',
            unsafe_allow_html=True,
        )

    with col_chunks:
        st.markdown("#### 🗂 Retrieved Chunks")
        for i, s in enumerate(st.session_state.get("last_sources", []), 1):
            render_chunk_card(s, i)

    if "last_latency" in st.session_state:
        st.markdown("#### ⏱ Latency Breakdown")
        total = st.session_state["last_latency"].get("total_ms", 0)
        st.caption(f"Total: **{total:.0f} ms**")
        fig = build_waterfall(st.session_state["last_latency"])
        st.plotly_chart(fig, use_container_width=True)
