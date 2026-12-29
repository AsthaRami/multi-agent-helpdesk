"""Clean, professional Streamlit UI for the Policy Operations Assistant."""

from __future__ import annotations

import html
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from graph import get_groq_api_key, run_assistant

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
        "bg": "#F9FAFB",
        "surface": "#FFFFFF",
        "surface_muted": "#F3F4F6",
        "header_bg": "rgba(249, 250, 251, 0.92)",
        "border": "#E5E7EB",
        "input_border": "#D1D5DB",
        "text": "#111827",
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
        "bg": "#0B1220",
        "surface": "#111827",
        "surface_muted": "#1F2937",
        "header_bg": "rgba(11, 18, 32, 0.92)",
        "border": "#263244",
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
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
            background-color: {t["surface"]} !important;
            border-right: 1px solid {t["border"]} !important;
        }}
        [data-testid="stSidebar"] * {{
            color: {t["text_body"]};
        }}
        [data-testid="stSidebar"] svg {{
            fill: currentColor !important;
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
        [data-testid="stPopover"] button,
        [data-testid="stPopoverButton"],
        [data-testid="stPopover"] [data-testid="stBaseButton-secondary"] {{
            background-color: {t["surface"]} !important;
            color: {t["text_body"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 999px !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            padding: 0.34rem 0.9rem !important;
            box-shadow: none !important;
        }}
        [data-testid="stPopover"] button *,
        [data-testid="stPopoverButton"] * {{
            color: {t["text_body"]} !important;
        }}
        [data-testid="stPopover"] button svg,
        [data-testid="stPopoverButton"] svg {{
            fill: {t["text_muted"]} !important;
            color: {t["text_muted"]} !important;
        }}
        [data-testid="stPopover"] button:hover,
        [data-testid="stPopoverButton"]:hover {{
            border-color: {t["accent"]} !important;
            background-color: {t["accent_soft"]} !important;
            color: {t["accent_text"]} !important;
        }}
        [data-testid="stPopover"] button:hover *,
        [data-testid="stPopoverButton"]:hover * {{
            color: {t["accent_text"]} !important;
        }}
        [data-testid="stPopoverBody"],
        div[data-baseweb="popover"] > div {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 12px !important;
            color: {t["text_body"]} !important;
        }}
        [data-testid="stPopoverBody"] p,
        [data-testid="stPopoverBody"] span,
        [data-testid="stPopoverBody"] small {{
            color: {t["text_body"]} !important;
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
            border-radius: 12px !important;
            box-shadow: none !important;
        }}
        [data-testid="stChatInput"] > div:focus-within {{
            border-color: {t["accent"]} !important;
            box-shadow: 0 0 0 1px {t["accent"]} !important;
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
        [data-testid="stChatInput"] button,
        [data-testid="stChatInputSubmitButton"] {{
            background-color: {t["surface_muted"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stChatInput"] button:hover,
        [data-testid="stChatInputSubmitButton"]:hover {{
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stChatInput"] button svg,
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
        [class*="st-key-"][class*="_del_"] button {{
            text-align: center !important;
            padding: 0.56rem 0.25rem !important;
            justify-content: center !important;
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
            .st-key-dark_mode_switch {{
                top: 0.65rem !important;
                right: 0.85rem !important;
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
    source_cls = "po-pill-blue" if source == "hybrid-policy-rag" else "po-pill"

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

        _render_html(f'<div style="padding:0.15rem 0;">{"".join(rows_html)}</div>')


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
    if len(compact) <= 34:
        return compact or "New conversation"
    return compact[:31].rstrip() + "..."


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
                result = run_assistant(cleaned)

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
            st.markdown(assistant_msg["content"])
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

def _render_history_list(key_prefix: str) -> None:
    """Render saved conversations with open/delete actions."""
    if not st.session_state.conversations:
        st.caption("No saved conversations yet.")
        return

    for conv in st.session_state.conversations:
        cid = str(conv.get("id", ""))
        title = str(conv.get("title", "Conversation"))
        updated_at = str(conv.get("updated_at", ""))
        is_active = cid == st.session_state.active_chat_id
        label = f"Active: {title}" if is_active else title

        c_open, c_del = st.columns([5, 1], vertical_alignment="center")
        with c_open:
            if st.button(
                label,
                key=f"{key_prefix}_open_{cid}",
                use_container_width=True,
                help=updated_at,
            ):
                _open_conversation(cid)
                st.rerun()
        with c_del:
            if st.button(
                "×",
                key=f"{key_prefix}_del_{cid}",
                use_container_width=True,
                help="Delete chat",
            ):
                _delete_conversation(cid)
                st.rerun()
        if updated_at:
            st.caption(updated_at)

    if st.button("Clear history", key=f"{key_prefix}_clear_all", use_container_width=True):
        st.session_state.conversations = []
        _save_conversations([])
        _start_new_chat()
        st.rerun()


# ---------------------------------------------------------------------------
# Minimal Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Policy Ops")
    st.caption("Policy Operations Assistant")

    if st.button("New chat", key="new_chat_btn", use_container_width=True):
        _start_new_chat()
        st.rerun()

    st.markdown('<div class="po-sidebar-label">History</div>', unsafe_allow_html=True)
    _render_history_list("sb")

    _render_html('<hr class="po-divider">')
    st.markdown('<div class="po-sidebar-label">Quick Prompts</div>', unsafe_allow_html=True)
    for idx, sample in enumerate(SAMPLE_PROMPTS):
        if st.button(sample["label"], key=f"sidebar_sample_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample["prompt"]

# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------
_render_html(
    f"""
    <div class="po-header">
        <div class="po-badge-row" style="justify-content: space-between; align-items: center;">
            <h1 class="po-title">Policy Operations Assistant</h1>
            <span class="po-pill {status_cls}">● {status_label}</span>
        </div>
        <p class="po-subtitle">
            Get complete answers on refund policies, library rules, college notices, working-day deadlines, and support tickets.
        </p>
    </div>
    """
)

history_count = len(st.session_state.conversations)
bar_left, bar_right = st.columns([1.6, 5], vertical_alignment="center")
with bar_left:
    with st.popover(f"History ({history_count})"):
        if st.button("New chat", key="pop_new_chat", use_container_width=True):
            _start_new_chat()
            st.rerun()
        _render_html('<hr class="po-divider">')
        _render_history_list("pop")

queued_prompt = st.session_state.pending_prompt
st.session_state.pending_prompt = None

empty_placeholder = st.empty()
history_container = st.container()
live_turn_container = st.container()

if not st.session_state.messages and not queued_prompt:
    with empty_placeholder.container():
        _render_html(
            """
            <div class="po-empty">
                <h4>How can I help you today?</h4>
                <p>Select a common task below or type your question in the message bar.</p>
            </div>
            """
        )
        col1, col2 = st.columns(2)
        for idx, sample in enumerate(SAMPLE_PROMPTS[:4]):
            target_col = col1 if idx % 2 == 0 else col2
            with target_col:
                if st.button(
                    sample["label"],
                    key=f"hero_sample_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.pending_prompt = sample["prompt"]
                    st.rerun()

with history_container:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_assistant_extras(msg, theme_colors)

user_prompt = st.chat_input("Ask about refund policies, library rules, college notices, tickets, or working days…")
active_prompt = (queued_prompt or user_prompt or "").strip()

if active_prompt:
    empty_placeholder.empty()
    with live_turn_container:
        _stream_turn(active_prompt, theme_colors)
    st.rerun()
