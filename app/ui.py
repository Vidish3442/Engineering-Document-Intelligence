"""
Engineering Document Intelligence System — Streamlit UI.
"""

import io
import json

import pandas as pd
import streamlit as st

from app.config import AppConfig, get_openrouter_api_key
from app.rag import (
    build_vector_index,
    extract_equipment_tags,
    generate_answer,
)
from app.state import init_state


def _confidence_badge(score: float) -> str:
    if score >= 0.55:
        color, label = "#1b5e20", "High"
    elif score >= 0.30:
        color, label = "#e65100", "Medium"
    else:
        color, label = "#b71c1c", "Low"
    pct = int(score * 100)
    return (
        f'<span style="background:{color};color:#fff;padding:2px 10px;'
        f'border-radius:999px;font-size:0.82rem;font-weight:600;">'
        f'{label} confidence ({pct}%)</span>'
    )


def _file_signature(files) -> str:
    return "|".join(f"{f.name}:{f.size}" for f in files)


def render_app() -> None:
    config = AppConfig()

    st.set_page_config(
        page_title="Engineering Document Intelligence",
        page_icon="⚙️",
        layout="wide",
    )

    st.markdown("""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        /* ── Reset & global ── */
        html, body, [class*="css"], .stApp {
            font-family: 'Inter', sans-serif !important;
            background-color: #ffffff !important;
            color: #111827 !important;
        }

        /* ── Hide Streamlit branding ── */
        #MainMenu, footer { visibility: hidden; }

        /* ── Hero banner ── */
        .hero {
            display: flex;
            align-items: center;
            gap: 1.2rem;
            padding: 1.4rem 2rem;
            border-radius: 12px;
            background: #1d4ed8;
            margin-bottom: 1.6rem;
        }
        .hero-icon {
            font-size: 2.4rem;
            line-height: 1;
            flex-shrink: 0;
        }
        .hero h1 {
            margin: 0;
            color: #ffffff !important;
            font-size: 1.5rem;
            font-weight: 800;
            letter-spacing: -0.3px;
        }
        .hero p {
            margin: 0.25rem 0 0 0;
            color: #bfdbfe !important;
            font-size: 0.9rem;
            font-weight: 400;
        }

        /* ── Cards ── */
        .card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 10px;
            padding: 1.2rem 1.4rem;
            margin: 0.6rem 0;
            box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        }

        /* ── Answer block ── */
        .answer-block {
            background: #f8fafc;
            border: 1.5px solid #1d4ed8;
            border-radius: 10px;
            padding: 1rem 1.3rem;
            font-size: 1rem;
            font-weight: 500;
            color: #111827 !important;
            line-height: 1.75;
            margin: 0.8rem 0;
        }

        /* ── Source citation box ── */
        .source-box {
            background: #eff6ff;
            border-left: 4px solid #1d4ed8;
            padding: 0.55rem 1rem;
            border-radius: 6px;
            font-size: 0.88rem;
            font-weight: 600;
            color: #1e3a8a !important;
            margin-top: 0.5rem;
        }

        /* ── Equipment tag chips ── */
        .tag-chip {
            display: inline-block;
            padding: 3px 11px;
            margin: 3px;
            border-radius: 999px;
            background: #dbeafe;
            color: #1e40af;
            font-size: 0.8rem;
            font-weight: 700;
            border: 1px solid #93c5fd;
            letter-spacing: 0.2px;
        }

        /* ── Section label ── */
        .section-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #6b7280;
            letter-spacing: 0.8px;
            text-transform: uppercase;
            margin: 1.2rem 0 0.4rem 0;
        }

        /* ── Confidence badge ── */
        .badge {
            display: inline-block;
            padding: 3px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }

        /* ── Metric values ── */
        [data-testid="stMetricLabel"] p {
            font-weight: 600 !important;
            font-size: 0.82rem !important;
            color: #6b7280 !important;
        }
        [data-testid="stMetricValue"] {
            font-weight: 800 !important;
            color: #111827 !important;
        }

        /* ── Tab labels ── */
        button[data-baseweb="tab"] p {
            font-weight: 700 !important;
            font-size: 0.95rem !important;
            color: #374151 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: #1d4ed8 !important;
        }

        /* ── Expanders ── */
        details summary p {
            font-weight: 600 !important;
            color: #374151 !important;
        }

        /* ── Input box ── */
        .stTextInput input {
            border: 1.5px solid #d1d5db !important;
            border-radius: 8px !important;
            font-size: 0.97rem !important;
            color: #111827 !important;
            padding: 0.5rem 0.8rem !important;
        }
        .stTextInput input:focus {
            border-color: #1d4ed8 !important;
            box-shadow: 0 0 0 3px rgba(29,78,216,0.12) !important;
        }

        /* ── File uploader ── */
        [data-testid="stFileUploader"] {
            border: 2px dashed #93c5fd !important;
            border-radius: 10px !important;
            background: #f0f7ff !important;
        }

        /* ── Divider ── */
        hr {
            border-color: #e5e7eb !important;
        }

        /* ── Success / Info / Warning ── */
        .stSuccess, .stInfo, .stWarning {
            border-radius: 8px !important;
            font-weight: 500 !important;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero">
        <div class="hero-icon">⚙️</div>
        <div>
            <h1>Engineering Document Intelligence</h1>
            <p>Upload P&amp;IDs, datasheets, or scanned engineering docs — ask questions and extract tags.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    init_state()

    openrouter_api_key = get_openrouter_api_key()
    if not openrouter_api_key and not st.session_state.get("_shown_key_warning"):
        st.info("No OpenRouter API key found. Add 'openrouter' to .env or .streamlit/secrets.toml.")
        st.session_state._shown_key_warning = True

    # -----------------------------------------------------------------------
    # File upload
    # -----------------------------------------------------------------------
    uploaded_files = st.file_uploader(
        "Upload engineering documents (PDF or scanned images)",
        type=["pdf", "png", "jpg", "jpeg", "tiff", "tif", "bmp"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        sig = _file_signature(uploaded_files)
        needs_processing = (
            st.session_state.vector_db is None
            or st.session_state.indexed_signature != sig
        )

        if needs_processing:
            try:
                with st.spinner("Extracting text (OCR where needed), chunking, building FAISS index..."):
                    docs, chunks, vector_db, meta = build_vector_index(
                        uploaded_files,
                        chunk_size=config.chunk_size,
                        chunk_overlap=config.chunk_overlap,
                        embedding_model=config.embedding_model,
                    )
                    st.session_state.documents = docs
                    st.session_state.chunks = chunks
                    st.session_state.vector_db = vector_db
                    st.session_state.uploaded_names = [f.name for f in uploaded_files]
                    st.session_state.indexed_signature = sig
                    st.session_state.extraction_meta = meta

                total_pages = sum(m["total_pages"] for m in meta.values())
                ocr_pages  = sum(m["ocr_pages"]   for m in meta.values())
                st.success(
                    f"Indexed {len(uploaded_files)} file(s) — "
                    f"{total_pages} pages ({ocr_pages} via OCR), "
                    f"{len(chunks)} chunks."
                )
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")
                st.stop()
        else:
            st.success(f"Ready: {', '.join(st.session_state.uploaded_names)}")

    # -----------------------------------------------------------------------
    # Q&A — only shown after a doc is indexed
    # -----------------------------------------------------------------------
    if st.session_state.vector_db is not None:
        st.divider()
        query = st.text_input(
            "Ask a question about the document(s)",
            placeholder="e.g. What is the intended use of this equipment?",
        )

        if query:
            if not openrouter_api_key:
                st.error("OpenRouter API key is missing.")
                st.stop()

            with st.spinner("Searching and generating answer..."):
                answer, source_docs, context, confidence = generate_answer(
                    st.session_state.vector_db,
                    model_name=config.model_name,
                    query=query,
                    top_k=config.top_k,
                )

            # Store in session so tabs can both access without re-running
            st.session_state["_last_answer"]      = answer
            st.session_state["_last_source_docs"] = source_docs
            st.session_state["_last_context"]     = context
            st.session_state["_last_confidence"]  = confidence

        # Show tabs whenever we have a result
        if st.session_state.get("_last_answer"):
            answer      = st.session_state["_last_answer"]
            source_docs = st.session_state["_last_source_docs"]
            context     = st.session_state["_last_context"]
            confidence  = st.session_state["_last_confidence"]


            # -----------------------------------------------------------
            # -----------------------------------------------------------
            st.markdown(_confidence_badge(confidence), unsafe_allow_html=True)
            st.markdown(
                f'<div class="answer-block">{answer}</div>',
                unsafe_allow_html=True,
            )

            if "not found in document" in answer.lower():
                st.warning("Answer not found in the uploaded document.  \n💡 Try rephrasing — e.g. 'design pressure', 'startup procedure', or include a tag number.")

            if source_docs:
                st.markdown('<p class="section-label">📄 Source Citations</p>', unsafe_allow_html=True)
                for doc in source_docs[:2]:
                    src    = doc.metadata.get("source", "unknown")
                    page   = doc.metadata.get("page", "?")
                    method = doc.metadata.get("method", "")
                    label  = " (OCR)" if method == "ocr" else ""
                    st.markdown(
                        f'<div class="source-box">📄 {src} — Page {page}{label}</div>',
                        unsafe_allow_html=True,
                    )

                st.divider()
                with st.expander(f"🔍 View retrieved context ({len(source_docs)} chunks used to generate this answer)", expanded=False):
                    st.caption("These are the raw passages from your document that the AI searched through to produce the answer above.")
                    for i, doc in enumerate(source_docs, 1):
                        page   = doc.metadata.get("page", "?")
                        src    = doc.metadata.get("source", "")
                        method = doc.metadata.get("method", "")
                        lbl    = f"Chunk {i} — {src}, Page {page}" + (" [OCR]" if method == "ocr" else "")
                        with st.expander(lbl):
                            preview = doc.page_content[:600]
                            if len(doc.page_content) > 600:
                                preview += "..."
                            st.write(preview)
                            tags = extract_equipment_tags(doc.page_content)
                            if tags:
                                chips = "".join(f'<span class="tag-chip">{t}</span>' for t in tags)
                                st.markdown(f"Tags found: {chips}", unsafe_allow_html=True)

            # -----------------------------------------------------------
            # -----------------------------------------------------------
    else:
        st.info("Upload one or more engineering documents to begin.")
