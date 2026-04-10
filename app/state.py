import streamlit as st

STATE_DEFAULTS = {
    "documents": None,
    "chunks": None,
    "vector_db": None,
    "uploaded_names": [],
    "indexed_signature": None,
    "extraction_meta": {},   # {filename: {total_pages, ocr_pages, equipment_tags, specs}}
    "_shown_key_warning": False,
}


def init_state() -> None:
    for key, default_value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_value
