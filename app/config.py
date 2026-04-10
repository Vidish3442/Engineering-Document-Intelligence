import os
from dataclasses import dataclass

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    model_name: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "5"))


def get_openrouter_api_key() -> str | None:
    env_key = os.getenv("openrouter") or os.getenv("OPENROUTER_API_KEY")
    if env_key:
        return env_key
    try:
        key = st.secrets.get("openrouter")
        if not key:
            key = st.secrets.get("OPENROUTER_API_KEY")
        return key
    except StreamlitSecretNotFoundError:
        return None
