"""Clean, professional Streamlit UI for the Policy Operations Assistant."""

from __future__ import annotations

import html
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from tools.config import load_runtime_secrets

# Populate os.environ from local `.env` and Streamlit Cloud `st.secrets` at startup
load_runtime_secrets()

from graph import get_groq_api_key, run_assistant
from tools.session_rag import (
    MAX_UPLOAD_PAGES,
    build_session_index,
    clear_persisted_index,
    list_default_kb_documents,
    load_persisted_index,
    merge_session_indexes,
    remove_document_from_index,
    save_persisted_index,
    validate_uploaded_pdfs,
)

st.set_page_config(
    page_title="Policy Ops Assistant",
    layout="wide",
    initial_sidebar_state="auto",
)

SAMPLE_PROMPTS = [
    {
        "label": "Refund timeline & documents",
        "prompt": "What is the refund timeline and what documents do I need to submit?",
    },
    {
        "label": "Library rules & fines",
        "prompt": "How many books can I borrow from the library and what is the overdue fine?",
    },
    {
        "label": "Latest college notices",
        "prompt": "What are the latest official college notices about exams, attendance, and scholarships?",
    },
    {
        "label": "Calculate 10 working days",
        "prompt": "Calculate 10 working days from 2026-12-29 for a refund SLA deadline.",
    },
    {
        "label": "Draft a support ticket",
        "prompt": "Draft an urgent support ticket for a fee refund stuck past 10 working days after receipt upload.",
    },
]

_THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#FFFFFF",
        "sidebar_bg": "#F9F9F9",
        "surface": "#FFFFFF",
        "surface_muted": "#EFEFEF",
        "header_bg": "rgba(255, 255, 255, 0.92)",
        "border": "#E5E7EB",
        "input_border": "#D9D9E3",
        "text": "#0D0D0D",
        "text_body": "#1F2937",
        "text_muted": "#6B7280",
        "accent": "#2563EB",
        "accent_soft": "#EFF6FF",
        "accent_border": "#BFDBFE",
        "accent_text": "#1D4ED8",
        "green_bg": "#ECFDF5",
        "green_border": "#A7F3D0",
        "green_text": "#065F46",
        "amber_bg": "#FFFBEB",
        "amber_border": "#FDE68A",
        "amber_text": "#92400E",
        "row_divider": "#F3F4F6",
    },
    "dark": {
        "bg": "#0F1117",
        "sidebar_bg": "#151922",
        "surface": "#161B26",
        "surface_muted": "#232A38",
        "header_bg": "rgba(15, 17, 23, 0.92)",
        "border": "#262E3D",
        "input_border": "#334155",
        "text": "#F8FAFC",
        "text_body": "#E2E8F0",
        "text_muted": "#94A3B8",
        "accent": "#3B82F6",
        "accent_soft": "#172554",
        "accent_border": "#1E40AF",
        "accent_text": "#93C5FD",
        "green_bg": "#064E3B",
        "green_border": "#065F46",
        "green_text": "#6EE7B7",
        "amber_bg": "#451A03",
        "amber_border": "#78350F",
        "amber_text": "#FCD34D",
        "row_divider": "#1F2937",
    },
}


def _render_html(markup: str) -> None:
    """Render HTML/CSS safely without CommonMark indented-code-block quirks."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _apply_theme(theme_name: str) -> dict[str, str]:
    t = _THEMES[theme_name]
    color_scheme = "dark" if theme_name == "dark" else "light"
    _render_html(
        f"""
        <style>
        html, body, .stApp {{
            color-scheme: {color_scheme} !important;
        }}
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] {{
            background-color: {t["bg"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stAppDeployButton"], .stAppDeployButton {{
            display: none !important;
        }}
        [data-testid="stHeader"], [data-testid="stToolbar"] {{
            background-color: {t["header_bg"]} !important;
            color: {t["text_body"]} !important;
            backdrop-filter: blur(8px);
            border-bottom: 1px solid {t["border"]};
        }}
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] span,
        [data-testid="stHeader"] svg,
        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] svg {{
            color: {t["text_body"]} !important;
            fill: currentColor !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {t["sidebar_bg"]} !important;
            border-right: 1px solid {t["border"]} !important;
        }}
        [data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"],
        [data-testid="stSidebarUserContent"] {{
            background-color: {t["sidebar_bg"]} !important;
            border-right: none !important;
            box-shadow: none !important;
        }}
        @media (min-width: 769px) {{
            [data-testid="stSidebar"][aria-expanded="true"] {{
                min-width: 260px !important;
                max-width: 280px !important;
            }}
        }}
        [data-testid="stSidebar"] * {{
            color: {t["text_body"]};
        }}
        [data-testid="stSidebar"] svg {{
            fill: currentColor !important;
        }}
        .po-corner-status {{
            position: fixed !important;
            top: 0.68rem !important;
            right: 8.75rem !important;
            z-index: 999999 !important;
            pointer-events: auto;
        }}
        [data-testid="stFileUploader"] {{
            margin-bottom: 0.35rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {t["surface"]} !important;
            border: 1px dashed {t["input_border"]} !important;
            border-radius: 10px !important;
            padding: 0.65rem 0.6rem !important;
            color: {t["text_muted"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] * {{
            color: {t["text_body"]} !important;
            font-size: 0.78rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: {t["surface_muted"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 8px !important;
            padding: 0.25rem 0.6rem !important;
        }}
        [data-testid="stFileUploaderFile"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 8px !important;
            padding: 0.25rem 0.45rem !important;
        }}
        [data-testid="stFileUploaderFile"] * {{
            color: {t["text_body"]} !important;
            font-size: 0.76rem !important;
        }}
        .po-doc-item {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            padding: 0.26rem 0.35rem;
            border-radius: 6px;
            font-size: 0.78rem;
            color: {t["text_body"]};
            line-height: 1.3;
        }}
        .po-doc-name {{
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            min-width: 0;
        }}
        .po-doc-meta {{
            color: {t["text_muted"]};
            font-size: 0.71rem;
            white-space: nowrap;
            flex-shrink: 0;
        }}
        .st-key-dark_mode_switch {{
            position: fixed !important;
            top: 0.72rem !important;
            right: 1.25rem !important;
            z-index: 999999 !important;
            width: auto !important;
            margin: 0 !important;
        }}
        .st-key-dark_mode_switch [data-testid="stWidgetLabel"] p,
        .st-key-dark_mode_switch label,
        .st-key-dark_mode_switch span {{
            color: {t["text_body"]} !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            white-space: nowrap !important;
        }}
        [data-testid="stSidebarContent"] {{
            background-color: {t["sidebar_bg"]} !important;
        }}
        [data-testid="stToggle"] label:has(input:checked) > div:first-of-type,
        [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type {{
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
        }}
        [data-testid="stToggle"] label > div:first-of-type {{
            background-color: {t["input_border"]} !important;
        }}
        [data-testid="stSpinner"] * {{
            color: {t["text_body"]} !important;
        }}
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            max-width: 860px !important;
            padding-top: 4.75rem !important;
            padding-bottom: 6rem !important;
        }}
        .po-header {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.15rem;
        }}
        .po-title {{
            font-size: 1.3rem;
            font-weight: 650;
            color: {t["text"]};
            margin: 0;
            letter-spacing: -0.02em;
        }}
        .po-subtitle {{
            font-size: 0.9rem;
            color: {t["text_muted"]};
            margin: 0.3rem 0 0 0;
        }}
        .po-badge-row {{
            display: flex;
            gap: 0.45rem;
            flex-wrap: wrap;
            align-items: center;
        }}
        .po-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            font-size: 0.74rem;
            font-weight: 500;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            border: 1px solid {t["border"]};
            background: {t["surface_muted"]};
            color: {t["text_body"]};
            white-space: nowrap;
        }}
        .po-pill-green {{
            background: {t["green_bg"]};
            border-color: {t["green_border"]};
            color: {t["green_text"]};
        }}
        .po-pill-amber {{
            background: {t["amber_bg"]};
            border-color: {t["amber_border"]};
            color: {t["amber_text"]};
        }}
        .po-pill-blue {{
            background: {t["accent_soft"]};
            border-color: {t["accent_border"]};
            color: {t["accent_text"]};
        }}
        [data-testid="stChatMessage"] {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 12px !important;
            padding: 1rem 1.2rem !important;
            margin-bottom: 0.9rem !important;
        }}
        [data-testid="stChatMessageContent"] p,
        [data-testid="stChatMessageContent"] li,
        [data-testid="stChatMessageContent"] h1,
        [data-testid="stChatMessageContent"] h2,
        [data-testid="stChatMessageContent"] h3,
        [data-testid="stChatMessageContent"] h4,
        [data-testid="stChatMessageContent"] strong {{
            color: {t["text_body"]} !important;
            line-height: 1.62 !important;
        }}
        [data-testid="stChatMessageContent"] code {{
            background: {t["surface_muted"]} !important;
            color: {t["accent_text"]} !important;
            padding: 0.12rem 0.35rem;
            border-radius: 5px;
        }}
        [data-testid="stChatMessageContent"] table {{
            border-collapse: collapse !important;
            width: 100% !important;
            max-width: 100% !important;
            table-layout: auto !important;
            display: block !important;
            overflow-x: auto !important;
            -webkit-overflow-scrolling: touch;
            margin: 0.75rem 0 !important;
            background-color: {t["bg"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stChatMessageContent"] thead,
        [data-testid="stChatMessageContent"] tr {{
            background-color: transparent !important;
        }}
        [data-testid="stChatMessageContent"] th {{
            background-color: {t["surface_muted"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
            padding: 8px 12px !important;
            font-weight: 600 !important;
            text-align: left !important;
            vertical-align: top !important;
            white-space: nowrap !important;
            word-break: normal !important;
            overflow-wrap: break-word !important;
            min-width: 100px !important;
        }}
        [data-testid="stChatMessageContent"] td {{
            background-color: transparent !important;
            color: {t["text_body"]} !important;
            border: 1px solid {t["border"]} !important;
            padding: 8px 12px !important;
            vertical-align: top !important;
            word-break: normal !important;
            overflow-wrap: break-word !important;
            min-width: 100px !important;
        }}
        [data-testid="stChatMessageContent"] th:first-child,
        [data-testid="stChatMessageContent"] td:first-child,
        [data-testid="stChatMessageContent"] th:last-child,
        [data-testid="stChatMessageContent"] td:last-child {{
            min-width: 130px !important;
        }}
        [data-testid="stBottom"] {{
            background-color: {t["bg"]} !important;
            border-top: 1px solid {t["border"]} !important;
        }}
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"],
        .stChatFloatingInputContainer {{
            background-color: {t["bg"]} !important;
            border-top: none !important;
        }}
        [data-testid="stChatInput"] {{
            max-width: 860px !important;
            margin: 0 auto !important;
            background-color: transparent !important;
        }}
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] form,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {{
            background-color: {t["surface"]} !important;
            border-color: {t["input_border"]} !important;
            color: {t["text"]} !important;
            border-radius: 24px !important;
            box-shadow: {"0 2px 12px rgba(0, 0, 0, 0.25)" if theme_name == "dark" else "0 2px 12px rgba(15, 23, 42, 0.06)"} !important;
        }}
        [data-testid="stChatInput"] > div:focus-within {{
            border-color: {t["input_border"]} !important;
            box-shadow: {"0 2px 16px rgba(0, 0, 0, 0.35)" if theme_name == "dark" else "0 2px 16px rgba(15, 23, 42, 0.10)"} !important;
        }}
        [data-testid="stChatInput"] textarea {{
            background-color: transparent !important;
            color: {t["text"]} !important;
            border: none !important;
            box-shadow: none !important;
            caret-color: {t["text"]} !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {t["text_muted"]} !important;
        }}
        /* Attach / paperclip and remove-file buttons inside chat_input */
        [data-testid="stChatInput"] button:not([data-testid="stChatInputSubmitButton"]) {{
            background-color: transparent !important;
            color: {t["text_muted"]} !important;
            border: none !important;
            border-radius: 999px !important;
        }}
        [data-testid="stChatInput"] button:not([data-testid="stChatInputSubmitButton"]):hover {{
            background-color: {t["surface_muted"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stChatInput"] button:not([data-testid="stChatInputSubmitButton"]) svg {{
            fill: currentColor !important;
            color: inherit !important;
        }}
        /* Attached PDF chips inside chat_input */
        [data-testid="stChatInputFileChip"],
        [data-testid="stChatInput"] [data-testid="stFileUploaderFile"] {{
            background-color: {t["surface_muted"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["text"]} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stChatInputFileChip"] *,
        [data-testid="stChatInput"] [data-testid="stFileUploaderFile"] * {{
            color: {t["text"]} !important;
        }}
        /* Send button inside chat_input */
        [data-testid="stChatInputSubmitButton"] {{
            background-color: {t["accent"]} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 999px !important;
        }}
        [data-testid="stChatInputSubmitButton"]:hover {{
            opacity: 0.9 !important;
            background-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stChatInputSubmitButton"] svg {{
            fill: currentColor !important;
            color: inherit !important;
        }}
        .stButton button,
        [data-testid="stBaseButton-secondary"],
        [data-testid="stTooltipHoverTarget"] button {{
            background-color: {t["surface"]} !important;
            color: {t["text_body"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 10px !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            text-align: left !important;
            padding: 0.56rem 0.85rem !important;
            box-shadow: none !important;
        }}
        .stButton button *,
        [data-testid="stBaseButton-secondary"] *,
        [data-testid="stTooltipHoverTarget"] button * {{
            color: {t["text_body"]} !important;
        }}
        .stButton button:hover,
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stTooltipHoverTarget"] button:hover {{
            border-color: {t["accent"]} !important;
            background-color: {t["accent_soft"]} !important;
            color: {t["accent_text"]} !important;
        }}
        .stButton button:hover *,
        [data-testid="stBaseButton-secondary"]:hover *,
        [data-testid="stTooltipHoverTarget"] button:hover * {{
            color: {t["accent_text"]} !important;
        }}
        .st-key-new_chat_btn button {{
            background-color: {t["surface_muted"]} !important;
            color: {t["text"]} !important;
            border: none !important;
            border-radius: 10px !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            text-align: left !important;
            justify-content: flex-start !important;
            padding: 0.56rem 0.75rem !important;
            box-shadow: none !important;
        }}
        .st-key-new_chat_btn button * {{
            color: {t["text"]} !important;
        }}
        .st-key-new_chat_btn button:hover {{
            opacity: 0.88 !important;
            background-color: {t["surface_muted"]} !important;
            border: none !important;
        }}
        .po-recents-label {{
            font-size: 0.78rem;
            font-weight: 500;
            color: {t["text_muted"]};
            margin: 1.15rem 0 0.35rem 0.45rem;
        }}
        .po-hero-wrap {{
            text-align: center;
            padding: 5.5rem 1rem 2rem 1rem;
        }}
        .po-hero-title {{
            font-size: 1.85rem;
            font-weight: 500;
            color: {t["text"]};
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.02em;
        }}
        .po-hero-sub {{
            font-size: 0.9rem;
            color: {t["text_muted"]};
            margin: 0;
        }}
        .po-hero-desc {{
            max-width: 600px;
            margin: 0.7rem auto 0 auto;
            font-size: 0.94rem;
            line-height: 1.55;
            color: {t["text_muted"]};
        }}
        .po-cap-row {{
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            align-items: center;
            gap: 0.55rem;
            margin-top: 1.1rem;
        }}
        .po-cap-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.36rem 0.85rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
            color: {t["text_body"]};
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            user-select: none;
            cursor: default;
        }}
        .po-topbar-meta {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.9rem;
            padding-bottom: 0.65rem;
            border-bottom: 1px solid {t["border"]};
        }}
        [class*="st-key-hist_item_"] button,
        [class*="st-key-hist_active_"] button {{
            background-color: transparent !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.42rem 0.5rem !important;
            min-height: 0 !important;
            text-align: left !important;
            justify-content: flex-start !important;
            font-size: 0.86rem !important;
            font-weight: 400 !important;
            line-height: 1.35 !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}
        [class*="st-key-hist_item_"] button > div,
        [class*="st-key-hist_active_"] button > div {{
            width: 100% !important;
            display: flex !important;
            justify-content: flex-start !important;
            text-align: left !important;
        }}
        [class*="st-key-hist_item_"] button p,
        [class*="st-key-hist_active_"] button p {{
            width: 100% !important;
            text-align: left !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            margin: 0 !important;
        }}
        [class*="st-key-hist_active_"] button {{
            background-color: {t["surface_muted"]} !important;
            font-weight: 500 !important;
        }}
        [class*="st-key-hist_active_"] button * {{
            color: {t["text"]} !important;
        }}
        [class*="st-key-hist_item_"] button:hover,
        [class*="st-key-hist_active_"] button:hover {{
            background-color: {t["surface_muted"]} !important;
        }}
        [class*="st-key-hist_item_"] button:hover *,
        [class*="st-key-hist_active_"] button:hover * {{
            color: {t["text"]} !important;
        }}
        [class*="st-key-hist_del_"] button,
        [class*="st-key-doc_del_"] button {{
            background-color: transparent !important;
            border: none !important;
            border-radius: 6px !important;
            text-align: center !important;
            justify-content: center !important;
            padding: 0.35rem 0.25rem !important;
            min-height: 0 !important;
            font-size: 1rem !important;
            line-height: 1 !important;
        }}
        [class*="st-key-hist_del_"] button *,
        [class*="st-key-doc_del_"] button * {{
            color: {t["text_muted"]} !important;
        }}
        [class*="st-key-hist_del_"] button:hover,
        [class*="st-key-doc_del_"] button:hover {{
            background-color: {t["surface_muted"]} !important;
        }}
        [class*="st-key-hist_del_"] button:hover *,
        [class*="st-key-doc_del_"] button:hover * {{
            color: #EF4444 !important;
        }}
        .st-key-clear_history_btn button {{
            background-color: transparent !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 8px !important;
            text-align: center !important;
            justify-content: center !important;
            font-size: 0.8rem !important;
            padding: 0.42rem 0.75rem !important;
        }}
        .st-key-clear_history_btn button * {{
            color: {t["text_muted"]} !important;
        }}
        .st-key-clear_history_btn button:hover {{
            background-color: {t["surface_muted"]} !important;
            border-color: #EF4444 !important;
        }}
        .st-key-clear_history_btn button:hover * {{
            color: #EF4444 !important;
        }}
        [data-testid="stTooltipContent"] {{
            background-color: {t["surface_muted"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        .po-card {{
            background: {t["bg"]};
            border: 1px solid {t["border"]};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-top: 0.7rem;
            margin-bottom: 0.4rem;
        }}
        .po-card-title {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {t["text_muted"]};
            margin-bottom: 0.45rem;
        }}
        .po-citation {{
            display: inline-block;
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            padding: 0.28rem 0.6rem;
            margin: 0.2rem 0.3rem 0.2rem 0;
            font-size: 0.77rem;
            color: {t["text_body"]};
        }}
        .po-metric-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.65rem;
            margin-top: 0.4rem;
        }}
        .po-metric {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
        }}
        .po-metric-label {{
            font-size: 0.72rem;
            color: {t["text_muted"]};
            margin-bottom: 0.15rem;
        }}
        .po-metric-value {{
            font-size: 0.94rem;
            font-weight: 600;
            color: {t["text"]};
        }}
        .po-trace-row {{
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.3rem 0;
            border-bottom: 1px solid {t["row_divider"]};
            font-size: 0.81rem;
        }}
        .po-trace-row:last-child {{
            border-bottom: none;
        }}
        .po-empty {{
            background: {t["surface"]};
            border: 1px dashed {t["input_border"]};
            border-radius: 14px;
            padding: 1.4rem 1.5rem;
            margin-bottom: 1rem;
        }}
        .po-empty h4 {{
            margin: 0 0 0.25rem 0;
            font-size: 1rem;
            font-weight: 600;
            color: {t["text"]};
        }}
        .po-empty p {{
            margin: 0;
            font-size: 0.88rem;
            color: {t["text_muted"]};
        }}
        .po-sidebar-label {{
            font-size: 0.72rem;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["text_muted"]};
            margin: 1rem 0 0.45rem 0;
        }}
        [data-testid="stExpander"],
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary,
        [data-testid="stExpanderDetails"] {{
            background-color: {t["surface"]} !important;
            color: {t["text_body"]} !important;
            border-color: {t["border"]} !important;
        }}
        [data-testid="stExpander"] {{
            border: 1px solid {t["border"]} !important;
            border-radius: 10px !important;
            margin-top: 0.55rem !important;
            overflow: hidden !important;
        }}
        [data-testid="stExpander"] summary {{
            padding: 0.65rem 0.9rem !important;
        }}
        [data-testid="stExpander"] summary:hover {{
            background-color: {t["surface_muted"]} !important;
        }}
        [data-testid="stExpander"] summary *,
        [data-testid="stExpander"] p,
        [data-testid="stExpander"] span,
        [data-testid="stExpander"] small {{
            color: {t["text_body"]} !important;
        }}
        [data-testid="stExpander"] summary svg {{
            fill: {t["text_muted"]} !important;
            color: {t["text_muted"]} !important;
        }}
        [data-testid="stExpanderDetails"] {{
            border-top: 1px solid {t["border"]} !important;
            padding: 0.5rem 0.9rem 0.7rem 0.9rem !important;
        }}
        .po-doc-item {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.36rem 0.55rem;
            border-radius: 7px;
            background-color: {t["surface_muted"]};
            margin-bottom: 0.28rem;
            font-size: 0.78rem;
            border: 1px solid {t["border"]};
        }}
        .po-doc-name {{
            color: {t["text"]};
            font-weight: 500;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            min-width: 0;
        }}
        .po-doc-meta {{
            color: {t["text_muted"]};
            font-size: 0.71rem;
            white-space: nowrap;
            flex-shrink: 0;
        }}
        /* File uploader dark/light styling (compact, clean sidebar workspace) */
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {"#161b22" if theme_name == "dark" else t["surface"]} !important;
            border: 1px dashed {"#3b4454" if theme_name == "dark" else t["input_border"]} !important;
            border-radius: 10px !important;
            color: {"#e6edf3" if theme_name == "dark" else t["text_body"]} !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            min-height: auto !important;
            padding: 0.9rem 0.65rem !important;
            gap: 0.45rem !important;
            transition: border-color 0.18s ease, background-color 0.18s ease !important;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {t["accent"]} !important;
            background-color: {"rgba(59, 130, 246, 0.06)" if theme_name == "dark" else t["accent_soft"]} !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid="stFileUploaderDropzoneInstructions"] > div {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            margin: 0 auto !important;
            width: 100% !important;
        }}
        [data-testid="stFileUploaderDropzone"] *,
        [data-testid="stFileUploaderDropzoneInstructions"] *,
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] p {{
            color: {"#e6edf3" if theme_name == "dark" else t["text_body"]} !important;
            text-align: center !important;
        }}
        [data-testid="stFileUploaderDropzone"] small {{
            color: {"#8b949e" if theme_name == "dark" else t["text_muted"]} !important;
            font-size: 0.82rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] svg {{
            fill: {"#8b949e" if theme_name == "dark" else t["text_muted"]} !important;
            color: {"#8b949e" if theme_name == "dark" else t["text_muted"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: {"#21262d" if theme_name == "dark" else t["surface_muted"]} !important;
            border: 1px solid {"#3b4454" if theme_name == "dark" else t["border"]} !important;
            color: {"#e6edf3" if theme_name == "dark" else t["text"]} !important;
            border-radius: 10px !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            padding: 0.45rem 0.95rem !important;
            box-shadow: none !important;
            margin: 0 auto !important;
            align-self: center !important;
            justify-content: center !important;
            gap: 0.45rem !important;
        }}
        [data-testid="stFileUploaderDropzone"]:not(:has([data-testid="stFileUploaderFile"])) button {{
            border-radius: 8px !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            padding: 0.42rem 1.1rem !important;
            width: 100% !important;
            min-width: 0 !important;
            max-width: 100% !important;
            min-height: 2.15rem !important;
        }}
        [data-testid="stFileUploaderDropzone"]:not(:has([data-testid="stFileUploaderFile"])) button svg {{
            width: 1rem !important;
            height: 1rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] button:hover {{
            border-color: {t["accent"]} !important;
            color: {t["accent_text"]} !important;
        }}
        .st-key-index_pdfs_btn button,
        .st-key-index_pdfs_btn button[kind="primary"],
        .st-key-index_pdfs_btn [data-testid="stBaseButton-primary"],
        .st-key-index_pdfs_btn [data-testid="stBaseButton-secondary"] {{
            background-color: {t["accent"]} !important;
            border: 1px solid {t["accent"]} !important;
            color: #FFFFFF !important;
            border-radius: 12px !important;
            font-size: 0.94rem !important;
            font-weight: 600 !important;
            padding: 0.7rem 1.5rem !important;
            min-height: 2.75rem !important;
            text-align: center !important;
            justify-content: center !important;
            margin-top: 0.45rem !important;
        }}
        .st-key-index_pdfs_btn button *,
        .st-key-index_pdfs_btn button p,
        .st-key-index_pdfs_btn button span,
        .st-key-index_pdfs_btn button div,
        .st-key-index_pdfs_btn [data-testid="stBaseButton-primary"] *,
        .st-key-index_pdfs_btn [data-testid="stBaseButton-secondary"] * {{
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        .st-key-index_pdfs_btn button:hover,
        .st-key-index_pdfs_btn button:hover * {{
            opacity: 0.93 !important;
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        /* File uploader uploaded file chip (covers Streamlit 1.38–1.69+ DOM) */
        [data-testid="stFileUploader"] ul,
        [data-testid="stFileUploader"] section > div {{
            background-color: transparent !important;
        }}
        [data-testid="stFileUploader"] li,
        [data-testid="stFileUploader"] [role="listitem"],
        [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploaderFileData"],
        [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] {{
            background-color: {"#1c2128" if theme_name == "dark" else t["surface_muted"]} !important;
            border: 1px solid {"#30363d" if theme_name == "dark" else t["border"]} !important;
            border-radius: 8px !important;
            color: {"#e6edf3" if theme_name == "dark" else t["text"]} !important;
        }}
        [data-testid="stFileUploader"] li > div,
        [data-testid="stFileUploader"] [role="listitem"] > div,
        [data-testid="stFileUploaderFile"] div,
        [data-testid="stFileUploaderFileData"] div {{
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }}
        /* Target Streamlit 1.69 inner uploaded file card background */
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {{
            padding: 0.35rem 0.5rem !important;
        }}
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploader"] li span,
        [data-testid="stFileUploader"] [role="listitem"] span,
        [data-testid="stFileUploaderFile"] span,
        [data-testid="stFileUploaderFile"] p {{
            color: {"#e6edf3" if theme_name == "dark" else t["text"]} !important;
            text-align: left !important;
        }}
        [data-testid="stFileUploader"] li small,
        [data-testid="stFileUploader"] [role="listitem"] small,
        [data-testid="stFileUploaderFile"] small {{
            color: {"#8b949e" if theme_name == "dark" else t["text_muted"]} !important;
            text-align: left !important;
        }}
        [data-testid="stFileUploaderFile"] svg,
        [data-testid="stFileUploaderDeleteBtn"] svg {{
            fill: {"#8b949e" if theme_name == "dark" else t["text_muted"]} !important;
            color: {"#8b949e" if theme_name == "dark" else t["text_muted"]} !important;
        }}
        [data-testid="stFileUploaderDeleteBtn"] button,
        [data-testid="stFileUploaderDeleteBtn"] {{
            background-color: transparent !important;
            border: none !important;
        }}
        [data-testid="stFileUploaderDeleteBtn"] button:hover svg {{
            fill: #f85149 !important;
            color: #f85149 !important;
        }}
        /* Single clean border on Streamlit alerts (fixes double-border) */
        [data-testid="stAlert"] {{
            border: none !important;
            background: transparent !important;
            padding: 0 !important;
        }}
        [data-testid="stAlert"] [data-testid="stAlertContainer"] {{
            border-radius: 8px !important;
        }}
        [data-testid="stAlert"] [data-testid="stAlertContainer"] > div {{
            border: none !important;
            background: transparent !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"] {{
            background-color: {"rgba(46, 160, 67, 0.15)" if theme_name == "dark" else "#ECFDF5"} !important;
            border: 1px solid {"#2ea043" if theme_name == "dark" else "#A7F3D0"} !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) *,
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) svg {{
            color: {"#7ee787" if theme_name == "dark" else "#065F46"} !important;
            fill: {"#7ee787" if theme_name == "dark" else "#065F46"} !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"] {{
            background-color: {"rgba(56, 139, 253, 0.15)" if theme_name == "dark" else "#EFF6FF"} !important;
            border: 1px solid {"#388bfd" if theme_name == "dark" else "#BFDBFE"} !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) *,
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) svg {{
            color: {"#79c0ff" if theme_name == "dark" else "#1D4ED8"} !important;
            fill: {"#79c0ff" if theme_name == "dark" else "#1D4ED8"} !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"] {{
            background-color: {"rgba(210, 153, 34, 0.15)" if theme_name == "dark" else "#FFFBEB"} !important;
            border: 1px solid {"#d29922" if theme_name == "dark" else "#FDE68A"} !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) *,
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) svg {{
            color: {"#e3b341" if theme_name == "dark" else "#92400E"} !important;
            fill: {"#e3b341" if theme_name == "dark" else "#92400E"} !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"] {{
            background-color: {"rgba(248, 81, 73, 0.15)" if theme_name == "dark" else "#FEF2F2"} !important;
            border: 1px solid {"#f85149" if theme_name == "dark" else "#FECACA"} !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) *,
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) svg {{
            color: {"#ffa198" if theme_name == "dark" else "#991B1B"} !important;
            fill: {"#ffa198" if theme_name == "dark" else "#991B1B"} !important;
        }}
        /* Auto-dismissing 5-second success banner */
        @keyframes poAutoHide {{
            0%, 82% {{
                opacity: 1;
                max-height: 72px;
                margin: 0.35rem 0 0.5rem 0;
                padding: 0.52rem 0.72rem;
                border-width: 1px;
            }}
            100% {{
                opacity: 0;
                max-height: 0;
                margin: 0;
                padding: 0 0.72rem;
                border-width: 0;
                overflow: hidden;
                pointer-events: none;
            }}
        }}
        .po-toast-success {{
            background-color: {"rgba(46, 160, 67, 0.15)" if theme_name == "dark" else "#ECFDF5"};
            border: 1px solid {"#2ea043" if theme_name == "dark" else "#A7F3D0"};
            color: {"#7ee787" if theme_name == "dark" else "#065F46"};
            border-radius: 8px;
            font-size: 0.82rem;
            font-weight: 500;
            line-height: 1.35;
            overflow: hidden;
            animation: poAutoHide 5s ease forwards;
        }}
        [data-testid="stProgress"] > div > div > div {{
            background-color: {t["accent"]} !important;
        }}
        [data-testid="stProgress"] * {{
            color: {t["text_muted"]} !important;
        }}
        .po-divider {{
            border: none !important;
            border-top: 1px solid {t["border"]} !important;
            background: transparent !important;
            opacity: 1 !important;
            height: 0 !important;
            margin: 0.85rem 0 !important;
        }}
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            overflow-x: hidden !important;
        }}
        .po-header, .po-title, .po-subtitle, .po-card, .po-citation, .po-trace-row,
        [data-testid="stChatMessageContent"] {{
            word-break: break-word;
            overflow-wrap: anywhere;
        }}
        .po-badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
        }}
        .po-citation {{
            max-width: 100%;
            word-break: break-word;
            overflow-wrap: anywhere;
        }}
        [data-testid="stExpanderDetails"] {{
            overflow-x: auto !important;
            -webkit-overflow-scrolling: touch;
        }}
        [data-testid="stExpanderDetails"] table,
        [data-testid="stExpanderDetails"] pre,
        [data-testid="stExpanderDetails"] [data-testid="stJson"],
        [data-testid="stChatMessageContent"] table,
        [data-testid="stChatMessageContent"] pre {{
            display: block;
            max-width: 100% !important;
            overflow-x: auto !important;
            -webkit-overflow-scrolling: touch;
        }}
        @media (max-width: 768px) {{
            .block-container,
            [data-testid="stMainBlockContainer"] {{
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-top: 4.4rem !important;
                padding-bottom: 5.5rem !important;
                max-width: 100% !important;
            }}
            .po-corner-status {{
                top: 0.66rem !important;
                right: 7.75rem !important;
            }}
            .po-corner-status .po-pill {{
                font-size: 0.68rem !important;
                padding: 0.18rem 0.5rem !important;
            }}
            .st-key-dark_mode_switch {{
                top: 0.65rem !important;
                right: 0.85rem !important;
            }}
            .po-hero-wrap {{
                padding: 2rem 0.5rem 1.25rem 0.5rem !important;
            }}
            .po-hero-title {{
                font-size: 1.5rem !important;
            }}
            .po-header {{
                padding: 0.95rem 1rem !important;
                margin-bottom: 0.9rem !important;
            }}
            .po-title {{
                font-size: 1.5rem !important;
                line-height: 1.25 !important;
                word-break: break-word;
                overflow-wrap: anywhere;
            }}
            .po-subtitle {{
                font-size: 0.85rem !important;
                line-height: 1.45 !important;
            }}
            [data-testid="stChatMessage"] {{
                padding: 0.85rem 0.9rem !important;
                margin-bottom: 0.75rem !important;
                gap: 0.55rem !important;
            }}
            [data-testid="stMain"] [data-testid="stHorizontalBlock"] {{
                flex-direction: column !important;
                gap: 0.5rem !important;
            }}
            [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="column"],
            [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                width: 100% !important;
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }}
            .po-metric-grid {{
                grid-template-columns: 1fr !important;
                gap: 0.5rem !important;
            }}
            .po-trace-row {{
                flex-direction: column !important;
                align-items: flex-start !important;
                gap: 0.2rem !important;
                width: 100% !important;
            }}
            .po-badge-row {{
                flex-wrap: wrap !important;
                gap: 0.4rem !important;
            }}
            .po-pill {{
                max-width: 100% !important;
                white-space: normal !important;
                word-break: break-word;
            }}
            [data-testid="stBottomBlockContainer"],
            .stChatFloatingInputContainer {{
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
            }}
            [data-testid="stChatInput"] {{
                width: 100% !important;
                max-width: 100% !important;
            }}
            [data-testid="stChatInput"] textarea {{
                font-size: 0.95rem !important;
            }}
            [data-testid="stExpander"] summary {{
                padding: 0.55rem 0.75rem !important;
            }}
            [data-testid="stExpanderDetails"] {{
                padding: 0.45rem 0.75rem 0.65rem 0.75rem !important;
            }}
        }}
        </style>
        """
    )
    return t


def _render_policy_card(policy_result: dict[str, Any]) -> None:
    grounded = bool(policy_result.get("grounded"))
    citations = policy_result.get("citations") or []
    latency_ms = round(float(policy_result.get("latency_sec", 0.0)) * 1000, 1)
    source = str(policy_result.get("source", "mock-fallback"))

    pill_cls = "po-pill-green" if grounded else "po-pill-amber"
    pill_text = "Grounded Policy" if grounded else "No Direct Match"
    source_cls = (
        "po-pill-blue"
        if source in ("hybrid-policy-rag", "session-uploaded-pdf")
        else "po-pill"
    )

    citations_html = ""
    if citations:
        chips = []
        for c in citations:
            if isinstance(c, dict):
                src = html.escape(str(c.get("source", "source")))
                sec = html.escape(str(c.get("section", "")))
                page = c.get("page")
                label = src
                if sec:
                    label += f" · {sec}"
                if page is not None:
                    label += f" (p. {page})"
            else:
                label = html.escape(str(c))
            chips.append(f'<span class="po-citation">{label}</span>')
        citations_html = f'<div style="margin-top:0.45rem;">{"".join(chips)}</div>'

    _render_html(
        f"""
        <div class="po-card">
            <div class="po-badge-row" style="justify-content: space-between;">
                <div class="po-badge-row">
                    <span class="po-pill {pill_cls}">{pill_text}</span>
                    <span class="po-pill {source_cls}">{html.escape(source)}</span>
                </div>
                <span class="po-pill">{latency_ms} ms</span>
            </div>
            {citations_html}
        </div>
        """
    )


def _render_ticket_card(ticket: dict[str, Any], t: dict[str, str]) -> None:
    priority_cls = "po-pill-amber" if ticket.get("priority") == "High" else "po-pill-blue"
    _render_html(
        f"""
        <div class="po-card">
            <div class="po-card-title">Support Ticket Draft</div>
            <div class="po-badge-row" style="margin-bottom:0.55rem;">
                <span class="po-pill">{html.escape(str(ticket.get("ticket_id", "")))}</span>
                <span class="po-pill {priority_cls}">Priority: {html.escape(str(ticket.get("priority", "Normal")))}</span>
                <span class="po-pill po-pill-blue">{html.escape(str(ticket.get("status", "Draft")))}</span>
            </div>
            <div style="font-size:0.9rem;color:{t["text"]};font-weight:600;margin-bottom:0.25rem;">
                {html.escape(str(ticket.get("subject", "")))}
            </div>
            <div style="font-size:0.81rem;color:{t["text_muted"]};margin-bottom:0.5rem;">
                Category: <strong style="color:{t["text_body"]};">{html.escape(str(ticket.get("category", "")))}</strong> ·
                Queue: <span style="color:{t["accent_text"]};">{html.escape(str(ticket.get("assigned_queue", "")))}</span>
            </div>
            <div style="font-size:0.84rem;color:{t["text_body"]};background:{t["surface"]};border:1px solid {t["border"]};border-radius:8px;padding:0.6rem 0.75rem;">
                {html.escape(str(ticket.get("details", "")))}
            </div>
        </div>
        """
    )


def _render_timeline_card(result: dict[str, Any]) -> None:
    if "error" in result:
        return
    _render_html(
        f"""
        <div class="po-card">
            <div class="po-card-title">Working-Day Summary</div>
            <div class="po-metric-grid">
                <div class="po-metric">
                    <div class="po-metric-label">Start Date</div>
                    <div class="po-metric-value">{html.escape(str(result.get("start_date", "")))}</div>
                </div>
                <div class="po-metric">
                    <div class="po-metric-label">Target Date (+{html.escape(str(result.get("working_days_added", 0)))} working)</div>
                    <div class="po-metric-value">{html.escape(str(result.get("end_date", "")))}</div>
                </div>
                <div class="po-metric">
                    <div class="po-metric-label">Calendar Span / Weekends</div>
                    <div class="po-metric-value">{html.escape(str(result.get("calendar_days_span", 0)))}d ({html.escape(str(result.get("weekends_skipped", 0)))} skipped)</div>
                </div>
            </div>
        </div>
        """
    )


def _render_execution_trace(trace: list[dict[str, Any]], t: dict[str, str]) -> None:
    if not trace:
        return

    with st.expander("Agent Execution Trace", expanded=False):
        rows_html = []
        for idx, item in enumerate(trace, start=1):
            step = html.escape(str(item.get("step", f"Step {idx}")))
            decision = html.escape(str(item.get("decision", ""))).replace("_", " ").title()
            tool = item.get("tool")
            tool_text = f" · {html.escape(str(tool))}()" if tool else ""
            source = item.get("source")
            source_text = f" · {html.escape(str(source))}" if source else ""
            latency_ms = round(float(item.get("latency_sec", 0.0)) * 1000, 1)

            rows_html.append(
                f'<div class="po-trace-row">'
                f'<span style="color:{t["text"]};font-weight:500;">{idx}. {step}{tool_text}</span>'
                f'<span style="color:{t["text_muted"]};">{decision}{source_text} · {latency_ms} ms</span>'
                f"</div>"
            )

            tool_out = item.get("tool_output") or {}
            previews = tool_out.get("chunk_previews") if isinstance(tool_out, dict) else None
            if previews:
                preview_items = []
                for p in previews:
                    p_src = html.escape(str(p.get("source", "")))
                    p_page = html.escape(str(p.get("page", "")))
                    p_chars = int(p.get("chars", 0))
                    p_txt = html.escape(str(p.get("preview", ""))) or "(empty text)"
                    preview_items.append(
                        f'<div style="font-size:0.74rem;padding:0.28rem 0.45rem;margin-top:0.25rem;'
                        f'border-radius:6px;background:{t["bg"]};border:1px solid {t["border"]};">'
                        f'<div style="color:{t["accent_text"]};font-weight:500;">'
                        f'{p_src} · p. {p_page} ({p_chars} chars)</div>'
                        f'<div style="color:{t["text_muted"]};word-break:break-word;">{p_txt}</div>'
                        f"</div>"
                    )
                rows_html.append(
                    f'<div style="margin:0.35rem 0 0.25rem 0;">'
                    f'<div style="font-size:0.72rem;font-weight:600;color:{t["text_muted"]};'
                    f'text-transform:uppercase;letter-spacing:0.04em;">Retrieved Chunks (first 100 chars)</div>'
                    f'{"".join(preview_items)}</div>'
                )

        _render_html(f'<div style="padding:0.15rem 0;">{"".join(rows_html)}</div>')


_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


def _sanitize_markdown(text: str) -> str:
    """Replace raw `<br>` HTML tags so Markdown tables and prose render cleanly."""
    if not text or "<br" not in text.lower():
        return text

    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            lines.append(_BR_TAG_RE.sub("; ", line))
        else:
            lines.append(_BR_TAG_RE.sub("\n", line))
    return "\n".join(lines)


def _render_assistant_extras(msg: dict[str, Any], t: dict[str, str]) -> None:
    if msg.get("policy_result"):
        _render_policy_card(msg["policy_result"])
    elif msg.get("action_type") == "ticket_draft" and msg.get("action_result"):
        _render_ticket_card(msg["action_result"], t)
    elif msg.get("action_type") == "timeline_calc" and msg.get("action_result"):
        _render_timeline_card(msg["action_result"])

    _render_execution_trace(msg.get("agent_trace") or [], t)


_HISTORY_FILE = Path(__file__).resolve().parent / "chat_history.json"


def _load_conversations() -> list[dict[str, Any]]:
    if not _HISTORY_FILE.is_file():
        return []
    try:
        data = json.loads(_HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_conversations(conversations: list[dict[str, Any]]) -> None:
    try:
        _HISTORY_FILE.write_text(
            json.dumps(conversations, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    except OSError:
        pass


def _make_title(text: str) -> str:
    compact = " ".join((text or "").strip().split())
    if len(compact) <= 90:
        return compact or "New conversation"
    return compact[:87].rstrip() + "..."


def _save_active_conversation() -> None:
    messages = st.session_state.messages
    if not messages:
        return

    conv_id = st.session_state.active_chat_id
    if not conv_id:
        conv_id = uuid.uuid4().hex[:10]
        st.session_state.active_chat_id = conv_id

    first_user_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    title = _make_title(first_user_msg)
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    conversations = [c for c in st.session_state.conversations if c.get("id") != conv_id]
    conversations.insert(
        0,
        {
            "id": conv_id,
            "title": title,
            "updated_at": updated_at,
            "messages": list(messages),
        },
    )
    st.session_state.conversations = conversations
    _save_conversations(conversations)


def _start_new_chat() -> None:
    st.session_state.active_chat_id = None
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def _open_conversation(conv_id: str) -> None:
    for conv in st.session_state.conversations:
        if conv.get("id") == conv_id:
            st.session_state.active_chat_id = conv_id
            st.session_state.messages = list(conv.get("messages") or [])
            st.session_state.pending_prompt = None
            return


def _delete_conversation(conv_id: str) -> None:
    conversations = [c for c in st.session_state.conversations if c.get("id") != conv_id]
    st.session_state.conversations = conversations
    _save_conversations(conversations)
    if st.session_state.active_chat_id == conv_id:
        _start_new_chat()


@st.cache_data(show_spinner=False, ttl=60)
def _get_default_kb_docs() -> list[dict[str, Any]]:
    return list_default_kb_documents()


def _init_session() -> None:
    if "conversations" not in st.session_state:
        st.session_state.conversations = _load_conversations()
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    if "session_rag_index" not in st.session_state:
        st.session_state.session_rag_index = load_persisted_index()
    if "doc_warnings" not in st.session_state:
        st.session_state.doc_warnings = []
    if "doc_errors" not in st.session_state:
        st.session_state.doc_errors = []
    if "doc_status" not in st.session_state:
        st.session_state.doc_status = ""
    if "doc_status_ts" not in st.session_state:
        st.session_state.doc_status_ts = 0.0
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def _stream_turn(prompt: str, t: dict[str, str]) -> None:
    """Render user bubble immediately, show spinner, then swap in final assistant response."""
    cleaned = prompt.strip()
    if not cleaned:
        return

    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.chat_message("user"):
        st.markdown(cleaned)

    with st.chat_message("assistant"):
        assistant_placeholder = st.empty()
        with assistant_placeholder.container():
            with st.spinner("Routing and retrieving..."):
                result = run_assistant(
                    cleaned,
                    session_index=st.session_state.get("session_rag_index"),
                )

        assistant_msg = {
            "role": "assistant",
            "content": result.get("final_answer", ""),
            "intent": result.get("intent", "general"),
            "policy_result": result.get("policy_result"),
            "action_result": result.get("action_result"),
            "action_type": result.get("action_type"),
            "agent_trace": result.get("agent_trace", []),
        }

        assistant_placeholder.empty()
        with assistant_placeholder.container():
            st.markdown(_sanitize_markdown(assistant_msg["content"]), unsafe_allow_html=False)
            _render_assistant_extras(assistant_msg, t)

    st.session_state.messages.append(assistant_msg)
    _save_active_conversation()


_init_session()
groq_configured = bool(get_groq_api_key())

# ---------------------------------------------------------------------------
# Fixed Top-Right Dark Mode Toggle
# ---------------------------------------------------------------------------
dark_mode = st.toggle(
    "Dark mode",
    value=st.session_state.dark_mode,
    key="dark_mode_switch",
)
st.session_state.dark_mode = dark_mode
theme_colors = _apply_theme("dark" if dark_mode else "light")

status_label = "Live AI Connected" if groq_configured else "Offline Demo Mode"
status_cls = "po-pill-green" if groq_configured else "po-pill-amber"
_render_html(
    f'<div class="po-corner-status"><span class="po-pill {status_cls}">● {status_label}</span></div>'
)

def _render_sidebar_history() -> None:
    """Render clean, flat ChatGPT-style recents list inside the left sidebar."""
    if not st.session_state.conversations:
        st.caption("No chats yet")
        return

    for conv in st.session_state.conversations:
        cid = str(conv.get("id", ""))
        title = str(conv.get("title", "Conversation"))
        updated_at = str(conv.get("updated_at", ""))
        is_active = cid == st.session_state.active_chat_id
        btn_key = f"hist_active_{cid}" if is_active else f"hist_item_{cid}"

        c_open, c_del = st.columns([6, 1], vertical_alignment="center")
        with c_open:
            if st.button(
                title,
                key=btn_key,
                use_container_width=True,
                help=f"{title} ({updated_at})" if updated_at else title,
            ):
                _open_conversation(cid)
                st.rerun()
        with c_del:
            if st.button(
                "×",
                key=f"hist_del_{cid}",
                use_container_width=True,
                help="Delete chat",
            ):
                _delete_conversation(cid)
                st.rerun()


def _render_doc_feedback() -> None:
    """Render validation errors, scan warnings, and 5-second auto-hiding status."""
    for err in st.session_state.doc_errors:
        st.error(err)
    for warn in st.session_state.doc_warnings:
        st.warning(warn)
    if st.session_state.doc_status:
        elapsed = time.time() - float(st.session_state.get("doc_status_ts", 0.0))
        if elapsed < 5.0:
            _render_html(
                f'<div class="po-toast-success">{html.escape(st.session_state.doc_status)}</div>'
            )
        else:
            st.session_state.doc_status = ""
            st.session_state.doc_status_ts = 0.0


def _index_uploaded_files(uploaded_files: list[Any]) -> bool:
    """Validate (50-page limit), chunk, embed, merge, and persist attached PDFs."""
    st.session_state.doc_errors = []
    st.session_state.doc_warnings = []
    st.session_state.doc_status = ""

    existing_index = st.session_state.get("session_rag_index")
    incoming_names = {str(getattr(f, "name", "")) for f in uploaded_files}
    kept_existing_pages = sum(
        int(d.get("pages", 0))
        for d in ((existing_index or {}).get("documents") or [])
        if str(d.get("name", "")) not in incoming_names
    )
    remaining_page_budget = max(0, MAX_UPLOAD_PAGES - kept_existing_pages)

    valid_files, val_errors = validate_uploaded_pdfs(
        uploaded_files,
        max_pages=remaining_page_budget,
    )
    if val_errors and kept_existing_pages > 0:
        val_errors = [
            f"Maximum {MAX_UPLOAD_PAGES} pages allowed across uploaded PDFs "
            f"({kept_existing_pages} already loaded). Remove a PDF or upload a smaller file."
        ]
    st.session_state.doc_errors = val_errors

    if not valid_files:
        return False

    indexed_ok = False
    progress = st.progress(0.0, text="Preparing PDFs...")
    try:
        def _on_progress(frac: float, msg: str) -> None:
            progress.progress(max(0.0, min(1.0, frac)), text=msg)

        new_index, scan_warnings = build_session_index(
            valid_files,
            progress_callback=_on_progress,
        )
        st.session_state.doc_warnings = scan_warnings
        if new_index is not None:
            merged_index = merge_session_indexes(existing_index, new_index)
            st.session_state.session_rag_index = merged_index
            save_persisted_index(merged_index)
            added_count = len(new_index["documents"])
            added_pages = new_index["total_pages"]
            st.session_state.doc_status = (
                f"Indexed {added_count} PDF(s) ({added_pages} pages)."
            )
            st.session_state.doc_status_ts = time.time()
            indexed_ok = True
        else:
            if not scan_warnings:
                st.session_state.doc_errors.append(
                    "No readable text could be extracted from the uploaded PDF(s)."
                )
    except Exception as exc:
        st.session_state.doc_errors.append(
            f"Indexing failed ({type(exc).__name__}): {exc}"
        )
    finally:
        progress.empty()

    return indexed_ok


def _render_active_documents(show_feedback: bool = False) -> None:
    """Render persisted uploaded PDFs (with individual remove ×) and default KB PDFs."""
    st.markdown('<div class="po-recents-label">Documents</div>', unsafe_allow_html=True)

    if show_feedback:
        _render_doc_feedback()

    default_docs = _get_default_kb_docs()
    uploaded_docs = (
        (st.session_state.session_rag_index or {}).get("documents") or []
    )
    if uploaded_docs:
        total_up_pages = sum(int(d.get("pages", 0)) for d in uploaded_docs)
        _render_html(
            f'<div style="font-size:0.74rem;color:{theme_colors["text_muted"]};'
            f'margin:0.2rem 0 0.25rem 0.1rem;">'
            f'Uploaded ({len(uploaded_docs)} · {total_up_pages}/{MAX_UPLOAD_PAGES}p)</div>'
        )
        for idx, doc in enumerate(uploaded_docs):
            raw_name = str(doc.get("name", "uploaded.pdf"))
            name = html.escape(raw_name)
            pages = int(doc.get("pages", 0))
            c_doc, c_rm = st.columns([6, 1], vertical_alignment="center")
            with c_doc:
                _render_html(
                    f'<div class="po-doc-item" style="margin-bottom:0;" title="{name}">'
                    f'<span class="po-doc-name">{name}</span>'
                    f'<span class="po-doc-meta">{pages}p · Uploaded</span>'
                    f"</div>"
                )
            with c_rm:
                if st.button(
                    "×",
                    key=f"doc_del_{idx}_{raw_name}",
                    use_container_width=True,
                    help=f"Remove {raw_name}",
                ):
                    st.session_state.session_rag_index = remove_document_from_index(
                        st.session_state.get("session_rag_index"),
                        raw_name,
                    )
                    st.session_state.doc_status = f"Removed {raw_name}."
                    st.session_state.doc_status_ts = time.time()
                    st.rerun()

    if default_docs:
        rows_html: list[str] = []
        for doc in default_docs:
            name = html.escape(str(doc.get("name", "policy.pdf")))
            pages = int(doc.get("pages", 0))
            rows_html.append(
                f'<div class="po-doc-item" title="{name}">'
                f'<span class="po-doc-name">{name}</span>'
                f'<span class="po-doc-meta">{pages}p · KB</span>'
                f"</div>"
            )
        _render_html(f'<div style="margin:0.35rem 0;">{"".join(rows_html)}</div>')
    elif not uploaded_docs:
        st.caption(f"No documents loaded yet.")

    if uploaded_docs:
        if st.button("Clear Uploaded PDFs", key="clear_uploaded_pdfs_btn", use_container_width=True):
            st.session_state.session_rag_index = None
            clear_persisted_index()
            st.session_state.doc_warnings = []
            st.session_state.doc_errors = []
            st.session_state.doc_status = ""
            st.session_state.doc_status_ts = 0.0
            st.session_state.uploader_key += 1
            st.rerun()


queued_prompt = st.session_state.pending_prompt
st.session_state.pending_prompt = None
is_landing_page = not st.session_state.messages and not queued_prompt

# ---------------------------------------------------------------------------
# Minimal ChatGPT-Style Left Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Policy Ops")

    if st.button("New chat", key="new_chat_btn", use_container_width=True):
        _start_new_chat()
        st.rerun()

    st.markdown('<div class="po-recents-label">Recents</div>', unsafe_allow_html=True)
    _render_sidebar_history()

    _render_html('<hr class="po-divider">')
    _render_active_documents(show_feedback=True)

    if st.session_state.conversations:
        _render_html('<hr class="po-divider">')
        if st.button("Clear history", key="clear_history_btn", use_container_width=True):
            st.session_state.conversations = []
            _save_conversations([])
            _start_new_chat()
            st.rerun()

# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------
if not is_landing_page:
    _render_html(
        f"""
        <div class="po-topbar-meta">
            <span style="font-size:0.95rem;font-weight:600;color:{theme_colors["text"]};">Policy Operations Assistant</span>
        </div>
        """
    )

empty_placeholder = st.empty()
history_container = st.container()
live_turn_container = st.container()

if is_landing_page:
    with empty_placeholder.container():
        _render_html(
            """
            <div class="po-hero-wrap">
                <h1 class="po-hero-title">Policy Operations Assistant</h1>
                <p class="po-hero-sub">Multi-Agent Helpdesk powered by Hybrid RAG (FAISS + BM25) &amp; LangGraph</p>
                <p class="po-hero-desc">
                    Routes queries across specialized agents to retrieve grounded policy answers with page citations, calculate working-day deadlines, and draft structured support tickets.
                </p>
                <div class="po-cap-row">
                    <span class="po-cap-badge">⚡ Multi-Agent Routing</span>
                    <span class="po-cap-badge">🔍 Hybrid RAG + Citations</span>
                    <span class="po-cap-badge">🎫 Tickets &amp; SLA Dates</span>
                </div>
            </div>
            """
        )

with history_container:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(_sanitize_markdown(msg["content"]), unsafe_allow_html=False)
                _render_assistant_extras(msg, theme_colors)
            else:
                st.markdown(msg["content"])

prompt = st.chat_input(
    "Ask a policy question, calculate working days, or draft a support ticket...",
    accept_file="multiple",
    file_type=["pdf"],
)

submitted_text = ""
submitted_files: list[Any] = []
if prompt is not None:
    if isinstance(prompt, str):
        submitted_text = prompt.strip()
    else:
        submitted_text = str(getattr(prompt, "text", "") or "").strip()
        submitted_files = list(getattr(prompt, "files", None) or [])

active_prompt = (queued_prompt or submitted_text).strip()

if submitted_files or active_prompt:
    if active_prompt:
        empty_placeholder.empty()

    with live_turn_container:
        if submitted_files:
            _index_uploaded_files(submitted_files)
        if active_prompt:
            _stream_turn(active_prompt, theme_colors)

    st.rerun()
