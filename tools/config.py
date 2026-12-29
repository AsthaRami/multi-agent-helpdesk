"""Runtime configuration loader supporting both local `.env` and Streamlit `st.secrets`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SUPPORTED_SECRET_KEYS = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_MODEL",
)


def resolve_rag_repo_dir() -> Optional[Path]:
    """Locate `hybrid-policy-rag` using relative paths (in-repo first, then sibling)."""
    candidates = (
        PROJECT_ROOT / "hybrid-policy-rag",
        PROJECT_ROOT.parent / "hybrid-policy-rag",
    )
    for path in candidates:
        if path.is_dir():
            return path
    return None


def resolve_kb_storage_dir() -> Optional[Path]:
    """Locate the built-in KB FAISS/BM25 storage folder using relative paths.

    Checks in order:
      1. `<repo>/storage` (recommended for Streamlit Cloud self-contained deploy)
      2. `<repo>/hybrid-policy-rag/storage` (vendored subfolder inside repo)
      3. `<parent>/hybrid-policy-rag/storage` (sibling folder in local dev)
    """
    candidates = (
        PROJECT_ROOT / "storage",
        PROJECT_ROOT / "hybrid-policy-rag" / "storage",
        PROJECT_ROOT.parent / "hybrid-policy-rag" / "storage",
    )
    required = ("faiss.index", "chunks.pkl", "bm25.pkl")
    for path in candidates:
        if path.is_dir() and all((path / name).is_file() for name in required):
            return path
    return None


def _read_streamlit_secret(key: str) -> str:
    """Safely read a key from Streamlit Cloud `st.secrets` without crashing locally."""
    try:
        import streamlit as st

        value = st.secrets.get(key)
        return str(value).strip() if value is not None else ""
    except Exception:
        return ""


def get_secret(key: str, default: str = "") -> str:
    """Fetch a config value from env vars, `.env`, or `st.secrets`."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val

    secret_val = _read_streamlit_secret(key)
    if secret_val:
        os.environ[key] = secret_val
        return secret_val

    return default


def load_runtime_secrets() -> None:
    """Load `.env` files and mirror Streamlit `st.secrets` into `os.environ` at startup."""
    local_env = PROJECT_ROOT / ".env"
    if local_env.is_file():
        load_dotenv(dotenv_path=local_env, override=False)

    rag_repo = resolve_rag_repo_dir()
    if rag_repo is not None:
        rag_env = rag_repo / ".env"
        if rag_env.is_file():
            load_dotenv(dotenv_path=rag_env, override=False)

    # Mirror Streamlit Cloud secrets into os.environ so Groq/Gemini/LangChain see them.
    for key in _SUPPORTED_SECRET_KEYS:
        if not os.getenv(key, "").strip():
            val = _read_streamlit_secret(key)
            if val:
                os.environ[key] = val

    # Treat GEMINI_API_KEY and GOOGLE_API_KEY as aliases when only one is configured.
    gemini = os.getenv("GEMINI_API_KEY", "").strip()
    google = os.getenv("GOOGLE_API_KEY", "").strip()
    if not gemini and google:
        os.environ["GEMINI_API_KEY"] = google
    elif gemini and not google:
        os.environ["GOOGLE_API_KEY"] = gemini


def get_groq_api_key() -> str:
    load_runtime_secrets()
    return get_secret("GROQ_API_KEY")


def get_gemini_api_key() -> str:
    load_runtime_secrets()
    return get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
