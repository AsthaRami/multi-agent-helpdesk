"""Tool implementations for the Multi-Agent Policy Operations Assistant."""

from tools.action_tool import calculate_working_days, draft_support_ticket
from tools.config import (
    get_gemini_api_key,
    get_groq_api_key,
    get_secret,
    load_runtime_secrets,
    resolve_kb_storage_dir,
    resolve_rag_repo_dir,
)
from tools.policy_tool import lookup_policy
from tools.session_rag import (
    MAX_UPLOAD_PAGES,
    build_session_index,
    clear_persisted_index,
    list_default_kb_documents,
    load_persisted_index,
    merge_session_indexes,
    query_session_rag,
    remove_document_from_index,
    save_persisted_index,
    validate_uploaded_pdfs,
)

__all__ = [
    "lookup_policy",
    "draft_support_ticket",
    "calculate_working_days",
    "load_runtime_secrets",
    "get_secret",
    "get_groq_api_key",
    "get_gemini_api_key",
    "resolve_kb_storage_dir",
    "resolve_rag_repo_dir",
    "MAX_UPLOAD_PAGES",
    "validate_uploaded_pdfs",
    "build_session_index",
    "save_persisted_index",
    "load_persisted_index",
    "clear_persisted_index",
    "merge_session_indexes",
    "remove_document_from_index",
    "query_session_rag",
    "list_default_kb_documents",
]
