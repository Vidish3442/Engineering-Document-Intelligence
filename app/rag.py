"""
Engineering Document Intelligence — RAG pipeline.
Supports: digital PDFs (PyMuPDF), scanned PDFs/images (Tesseract OCR),
multi-document indexing, equipment tag extraction, structured data export.
Uses LangChain RetrievalQA chain with MMR retriever + PromptTemplate.
"""

import io
import json
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# OCR / text extraction
# ---------------------------------------------------------------------------

def _is_scanned_page(page: fitz.Page, min_chars: int = 50) -> bool:
    """Return True if the page has too little selectable text (likely scanned)."""
    return len(page.get_text("text").strip()) < min_chars


def _ocr_page(page: fitz.Page, dpi: int = 300) -> str:
    """Rasterise a PDF page and run Tesseract OCR on it."""
    try:
        import pytesseract
        from PIL import Image

        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(img, config="--psm 6")
    except Exception as exc:
        return f"[OCR failed: {exc}]"


def _ocr_image_file(file_bytes: bytes) -> str:
    """Run Tesseract on a raw image file (PNG/JPG/TIFF)."""
    try:
        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(file_bytes))
        return pytesseract.image_to_string(img, config="--psm 6")
    except Exception as exc:
        return f"[OCR failed: {exc}]"


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """
    Extract text from every page of a PDF.
    Uses PyMuPDF for digital pages, Tesseract for scanned pages.
    Returns list of {page, text, method} dicts.
    """
    pages = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if len(text) >= 50:
                method = "pymupdf"
            else:
                text = _ocr_page(page)
                method = "ocr"
            pages.append({"page": page_num, "text": text, "method": method, "source": filename})
    return pages


def extract_text_from_image(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract text from a single image file via OCR."""
    text = _ocr_image_file(file_bytes)
    return [{"page": 1, "text": text, "method": "ocr", "source": filename}]


# ---------------------------------------------------------------------------
# Equipment tag extraction  (P&ID / datasheet patterns)
# ---------------------------------------------------------------------------

# Common ISA instrument tag patterns: FT-101, PV-201A, LIC-301, etc.
_TAG_PATTERN = re.compile(
    r"\b([A-Z]{1,4}[-_]?\d{3,5}[A-Z]?)\b"
)

def extract_equipment_tags(text: str) -> list[str]:
    """Return unique instrument/equipment tags found in text."""
    return sorted(set(_TAG_PATTERN.findall(text)))


# ---------------------------------------------------------------------------
# Chunking + vector index
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _get_embeddings(embedding_model: str):
    return HuggingFaceEmbeddings(model_name=embedding_model)


def build_vector_index(
    uploaded_files: list,          # list of Streamlit UploadedFile objects
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
) -> tuple[list[Document], list[Document], Any, dict]:
    """
    Build a FAISS index from one or more uploaded files (PDF or image).
    Returns (all_documents, chunks, vector_db, extraction_meta).
    extraction_meta: {filename: {pages, ocr_pages, tags, specs}}
    """
    all_documents: list[Document] = []
    extraction_meta: dict = {}

    for uf in uploaded_files:
        file_bytes = uf.read()
        fname = uf.name
        ext = Path(fname).suffix.lower()

        if ext == ".pdf":
            pages = extract_text_from_pdf(file_bytes, fname)
        elif ext in {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}:
            pages = extract_text_from_image(file_bytes, fname)
        else:
            continue

        ocr_count = sum(1 for p in pages if p["method"] == "ocr")
        full_text = " ".join(p["text"] for p in pages)
        tags = extract_equipment_tags(full_text)

        extraction_meta[fname] = {
            "total_pages": len(pages),
            "ocr_pages": ocr_count,
            "digital_pages": len(pages) - ocr_count,
            "equipment_tags": tags,
        }

        for p in pages:
            cleaned = _clean_text(p["text"])
            if len(cleaned) < 80:  # Filter out near-empty or image-only pages
                continue
            
            # Skip boilerplate pages like TOC, copyright, or publisher information
            SKIP_KEYWORDS = [
                "table of contents", "all rights reserved", "copyright",
                "published by", "www.alfalaval", "box 74", "reproduction",
                "no part of this", "rights reserved",
            ]
            if any(kw in cleaned.lower() for kw in SKIP_KEYWORDS):
                continue
            # Boost introduction/purpose sections so they rank higher in retrieval
            boost_keywords = ("introduction", "purpose", "intended use", "scope", "overview", "manual provides")
            if any(kw in cleaned.lower() for kw in boost_keywords):
                cleaned = "IMPORTANT SECTION: " + cleaned
            all_documents.append(
                Document(
                    page_content=cleaned,
                    metadata={"source": fname, "page": p["page"], "method": p["method"]},
                )
            )

    if not all_documents:
        raise ValueError("No meaningful text extracted from the uploaded file(s).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_documents)
    chunks = [c for c in chunks if len(c.page_content.strip()) > 50]

    if not chunks:
        raise ValueError("No meaningful chunks after splitting.")

    embeddings = _get_embeddings(embedding_model)
    vector_db = FAISS.from_documents(chunks, embeddings)

    return all_documents, chunks, vector_db, extraction_meta


# ---------------------------------------------------------------------------
# Q&A with confidence
# ---------------------------------------------------------------------------

def _rewrite_query(query: str) -> str:
    """Expand vague queries with domain synonyms to improve semantic match."""
    expansions = {
        "purpose":        "purpose intended use introduction manual provides overview what does this manual cover",
        "function":       "function intended use purpose overview description what does it do",
        "what is":        "what is description overview introduction purpose",
        "what does":      "what does purpose function overview introduction",
        "used for":       "used for intended use application purpose",
        "scope":          "scope purpose introduction overview",
        "about":          "about purpose overview introduction description",
        "describe":       "describe overview introduction purpose summary",
        "maintenance":    "maintenance service inspection procedure",
        "installation":   "installation mounting assembly procedure",
        "operating":      "operating operation procedure instructions",
        "startup":        "startup start-up commissioning procedure steps",
        "shutdown":       "shutdown stop procedure steps",
        "safety":         "safety warning caution hazard precaution PPE",
        "cleaning":       "cleaning CIP chemical liquid solution",
        "torque":         "torque tightening Nm bolt wrench",
        "specification":  "specification rating design data technical",
        "pressure":       "pressure bar psi design operating",
        "temperature":    "temperature design operating degrees",
    }
    q_lower = query.lower()
    extras = [exp for kw, exp in expansions.items() if kw in q_lower]
    return query + " " + " ".join(extras) if extras else query


# LangChain PromptTemplate — reasoning layer
_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an AI assistant for engineering documents (manuals, P&IDs, datasheets).

RULES:
1. Answer using ONLY the provided context.
2. For general questions (purpose, function, scope, overview, what does this manual cover):
   - Look for content in introduction, intended use, or overview sections first.
   - If the document title or type is visible (e.g. "Instruction Manual"), use it as evidence.
   - Provide a highly detailed and comprehensive answer. Summarise everything relevant found in the context. Do not be overly brief.
3. For specific technical questions (torque values, pressures, tag numbers, dimensions):
   - Only answer if the exact value is present in the context.
   - If not present, say exactly: "Not found in document."
4. Always provide thorough, multi-sentence answers or bullet points if there is enough information.
5. Include units, tag numbers, and page references when present. Do NOT invent values.

Context:
{context}

Question: {question}

Answer clearly and accurately:""",
)


def generate_answer(
    vector_db,
    model_name: str,
    query: str,
    top_k: int,
) -> tuple[str, list[Any], str, float]:
    """
    LCEL RAG chain: MMR retriever | PromptTemplate | ChatGroq | StrOutputParser.
    Returns (answer, source_docs, context, confidence).
    """
    expanded_query = _rewrite_query(query)

    # MMR retriever — fetch_k=25 gives enough candidates before re-ranking
    retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": max(top_k, 5), "fetch_k": max(top_k * 5, 25)},
    )

    # Retrieve docs manually so we can return them + build context string
    source_docs = retriever.invoke(expanded_query)
    source_docs = [d for d in source_docs if len(d.page_content.strip()) > 50]

    if not source_docs:
        return "Not found in document.", [], "", 0.0

    # Prioritise boosted intro/purpose chunks first
    boosted = [d for d in source_docs if d.page_content.startswith("IMPORTANT SECTION:")]
    others  = [d for d in source_docs if not d.page_content.startswith("IMPORTANT SECTION:")]
    ordered_docs = (boosted + others)[:top_k]

    context = "\n\n".join(d.page_content for d in ordered_docs)

    # LCEL chain: prompt | llm | output parser
    llm = ChatOpenAI(
        model=model_name, 
        base_url="https://openrouter.ai/api/v1", 
        api_key=os.getenv("openrouter") or os.getenv("OPENROUTER_API_KEY") or "MISSING_KEY"
    )

    chain = _QA_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": query})

    # Confidence: keyword overlap
    query_words = set(re.findall(r"\w+", query.lower()))
    scores = [
        len(query_words & set(re.findall(r"\w+", d.page_content.lower()))) / max(len(query_words), 1)
        for d in ordered_docs
    ]
    confidence = max(0.0, min(1.0, (sum(scores) / len(scores)) * 2.5))
    if "not found" not in answer.lower() and len(answer.strip()) > 30:
        confidence = min(1.0, confidence + 0.2)

    return answer, ordered_docs, context, confidence
