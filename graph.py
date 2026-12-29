"""LangGraph multi-agent workflow for the Policy Operations Assistant.

Graph topology (3 nodes):
    START -> router_node
               |-- "policy_query"                          -> policy_agent_node -> END
               |-- "ticket_draft" | "timeline_calc" | "general" -> action_agent_node -> END
"""

from __future__ import annotations

import json
import operator
import os
import re
import time
from datetime import date
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, START, StateGraph

from tools.action_tool import calculate_working_days, draft_support_ticket
from tools.config import get_groq_api_key as _get_groq_api_key, load_runtime_secrets
from tools.policy_tool import lookup_policy

load_runtime_secrets()

MODEL_NAME = "openai/gpt-oss-120b"

Intent = Literal["policy_query", "ticket_draft", "timeline_calc", "general"]
VALID_INTENTS: tuple[Intent, ...] = (
    "policy_query",
    "ticket_draft",
    "timeline_calc",
    "general",
)


class AgentState(TypedDict):
    """Shared state passed across the LangGraph workflow."""

    user_message: str
    intent: Intent
    router_reason: str
    final_answer: str
    policy_result: Optional[Dict[str, Any]]
    action_result: Optional[Dict[str, Any]]
    action_type: Optional[str]
    llm_mode: str
    session_index: Optional[Any]
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]


def get_groq_api_key() -> str:
    """Return the configured Groq API key from env, `.env`, or `st.secrets`."""
    return _get_groq_api_key()


def _get_groq_client() -> Groq | None:
    api_key = get_groq_api_key()
    if not api_key:
        return None
    return Groq(api_key=api_key)


def _extract_json(raw_text: str) -> dict[str, Any] | None:
    """Parse the first valid JSON object from raw LLM output."""
    if not raw_text:
        return None

    cleaned = raw_text.strip()
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[idx:])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _chat_completion(
    client: Groq,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> str:
    """Execute a single chat completion call against Groq (`openai/gpt-oss-120b`)."""
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (completion.choices[0].message.content or "").strip()


def _heuristic_intent(message: str, has_session_docs: bool = False) -> tuple[Intent, str]:
    """Deterministic fallback classifier used only when GROQ_API_KEY is unset."""
    lower = message.lower()

    ticket_terms = ("ticket", "raise a", "file a", "open a", "escalat", "support request", "complaint", "draft")
    calc_terms = ("working day", "business day", "calculate", "add ", "days from", "deadline", "when will", "target date")
    policy_terms = (
        "refund",
        "policy",
        "library",
        "book",
        "fine",
        "overdue",
        "notice",
        "exam",
        "attendance",
        "document",
        "receipt",
        "borrow",
        "scholarship",
        "circular",
        "rule",
        "tuition",
        "pdf",
        "uploaded",
        "file",
        "summarize",
        "summary",
    )

    if any(term in lower for term in ticket_terms):
        return "ticket_draft", "Matched ticket drafting / escalation keywords (local fallback)."
    if any(term in lower for term in calc_terms) and re.search(r"\d+", lower):
        return "timeline_calc", "Matched working-day calculation keywords with a numeric duration (local fallback)."
    if any(term in lower for term in policy_terms):
        return "policy_query", "Matched institutional policy / document keywords (local fallback)."
    if has_session_docs and len(lower.split()) >= 4:
        return "policy_query", "Active uploaded PDFs detected; routing question to document search (local fallback)."
    return "general", "No specialized tool keywords matched (local fallback)."


def _heuristic_ticket_args(message: str) -> dict[str, str]:
    lower = message.lower()
    if any(k in lower for k in ("refund", "fee", "tuition", "payment", "reimburs")):
        category = "Refund & Billing"
    elif any(k in lower for k in ("library", "book", "fine", "borrow")):
        category = "Library Services"
    elif any(k in lower for k in ("exam", "notice", "attendance", "scholarship", "academic")):
        category = "Academic & Notices"
    elif any(k in lower for k in ("portal", "login", "password", "wifi", "email")):
        category = "IT & Portal Support"
    else:
        category = "General Inquiry"

    compact = re.sub(r"^(please\s+)?(draft|create|open|raise|file)\s+(a\s+)?(support\s+)?ticket\s*(for|about|regarding)?\s*", "", message.strip(), flags=re.IGNORECASE)
    subject = (compact[:72].rstrip(" .") or "Policy Operations Support Request")
    if subject:
        subject = subject[0].upper() + subject[1:]

    return {
        "subject": subject,
        "category": category,
        "details": message.strip(),
    }


def _heuristic_calc_args(message: str) -> dict[str, Any]:
    date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", message)
    start_date = date_match.group(1) if date_match else date.today().isoformat()

    # Prefer a number explicitly tied to "days"; otherwise use the first standalone integer <= 365.
    days_match = re.search(r"\b(\d{1,3})\s*(?:working|business)?\s*days?\b", message, flags=re.IGNORECASE)
    if days_match:
        days = int(days_match.group(1))
    else:
        fallback_num = re.search(r"(?<!\d)(\d{1,3})(?!\d)", message.replace(start_date, ""))
        days = int(fallback_num.group(1)) if fallback_num else 10

    return {"start_date": start_date, "days": days}


# ---------------------------------------------------------------------------
# Node 1: Router
# ---------------------------------------------------------------------------
def router_node(state: AgentState) -> dict[str, Any]:
    """Classify the incoming message into one of four supported intents."""
    started = time.perf_counter()
    user_message = state["user_message"]
    session_index = state.get("session_index")
    has_session_docs = bool(session_index and session_index.get("chunks"))
    client = _get_groq_client()

    intent: Intent = "general"
    reason = ""
    mode = "groq"

    if client is None:
        intent, reason = _heuristic_intent(user_message, has_session_docs=has_session_docs)
        mode = "local_fallback"
    else:
        uploaded_hint = ""
        if has_session_docs:
            doc_names = ", ".join(d.get("name", "") for d in (session_index.get("documents") or [])[:5])
            uploaded_hint = (
                f"\nNote: The user has uploaded PDF document(s) in this session ({doc_names}). "
                'Route any question that could be answered from those PDFs to "policy_query".'
            )
        system_prompt = (
            "You are the intent router for a Multi-Agent Policy Operations Assistant. "
            "Classify the user's message into EXACTLY ONE intent:\n"
            '- "policy_query": questions about policies, refund timelines/documents, library rules, fines, exam notices, attendance, scholarships, circulars, institutional rules, or uploaded PDF documents.\n'
            '- "ticket_draft": requests to draft, create, raise, open, or file a support ticket or escalation.\n'
            '- "timeline_calc": requests to calculate working/business days, deadlines, or target dates from a start date.\n'
            '- "general": greetings, capabilities questions, or anything not requiring policy/document lookup, ticket drafting, or date calculation.\n'
            f"{uploaded_hint}\n\n"
            'Respond ONLY with valid JSON: {"intent": "<one_of_four>", "reason": "<one concise sentence>"}'
        )
        try:
            raw = _chat_completion(
                client=client,
                system_prompt=system_prompt,
                user_prompt=user_message,
                temperature=0.0,
                max_tokens=1024,
            )
            parsed = _extract_json(raw) or {}
            candidate = str(parsed.get("intent", "")).strip()
            if candidate in VALID_INTENTS:
                intent = candidate  # type: ignore[assignment]
                reason = str(parsed.get("reason", "Classified by Groq router.")).strip()
            else:
                intent, reason = _heuristic_intent(user_message, has_session_docs=has_session_docs)
                reason = f"Fallback after unexpected router output: {reason}"
        except Exception as exc:
            intent, reason = _heuristic_intent(user_message, has_session_docs=has_session_docs)
            reason = f"Groq router error ({type(exc).__name__}); used heuristic classification."
            mode = "local_fallback"

    next_agent = "policy_agent_node" if intent == "policy_query" else "action_agent_node"
    latency_sec = round(time.perf_counter() - started, 4)

    trace_entry = {
        "step": "Router",
        "agent": "router_node",
        "decision": intent,
        "next_node": next_agent,
        "reason": reason,
        "tool": None,
        "tool_input": None,
        "tool_output": None,
        "latency_sec": latency_sec,
        "mode": mode,
    }

    return {
        "intent": intent,
        "router_reason": reason,
        "llm_mode": mode,
        "agent_trace": [trace_entry],
    }


def route_after_router(state: AgentState) -> Literal["policy_agent_node", "action_agent_node"]:
    """Conditional edge selecting the specialist node based on router intent."""
    if state["intent"] == "policy_query":
        return "policy_agent_node"
    return "action_agent_node"


# ---------------------------------------------------------------------------
# Node 2: Policy Agent
# ---------------------------------------------------------------------------
def policy_agent_node(state: AgentState) -> dict[str, Any]:
    """Call `lookup_policy()` and optionally polish the grounded response."""
    started = time.perf_counter()
    user_message = state["user_message"]
    policy_result = lookup_policy(user_message, session_index=state.get("session_index"))

    final_answer = policy_result["answer"]
    policy_source = str(policy_result.get("source", "mock-fallback"))
    mode = state.get("llm_mode", "local_fallback")
    client = _get_groq_client()

    # Skip a second LLM pass when a live RAG engine already generated a cited answer.
    if policy_source in ("hybrid-policy-rag", "session-uploaded-pdf"):
        mode = "groq"
    elif client is not None and policy_result["grounded"]:
        system_prompt = (
            "You are a professional Policy Operations Assistant. Provide a complete, "
            "well-structured answer using ONLY the retrieved policy text below. Use clear "
            "headings and bullet points, and preserve every exact number, timeline, fine, "
            "rule, and required document. Do NOT use raw HTML tags like `<br>` inside Markdown "
            "tables; prefer structured Markdown headings + bullet points or concise comma-separated "
            "text inside cells. Do not omit relevant details or invent facts."
        )
        user_prompt = (
            f"User Question:\n{user_message}\n\n"
            f"Retrieved Policy Text:\n{policy_result['answer']}"
        )
        try:
            synthesized = _chat_completion(
                client=client,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                max_tokens=2048,
            )
            if synthesized and len(synthesized) >= 40:
                final_answer = synthesized
                mode = "groq"
        except Exception:
            # Keep the exact retrieved policy answer if synthesis fails.
            mode = "local_fallback"

    latency_sec = round(time.perf_counter() - started, 4)

    trace_entry = {
        "step": "Policy Agent",
        "agent": "policy_agent_node",
        "decision": "grounded_lookup" if policy_result["grounded"] else "no_policy_match",
        "next_node": "END",
        "reason": f"Called lookup_policy() via {policy_source}.",
        "source": policy_source,
        "tool": "lookup_policy",
        "tool_input": {"query": user_message},
        "tool_output": policy_result,
        "latency_sec": latency_sec,
        "mode": mode,
    }

    return {
        "policy_result": policy_result,
        "action_result": None,
        "action_type": None,
        "final_answer": final_answer,
        "agent_trace": [trace_entry],
    }


# ---------------------------------------------------------------------------
# Node 3: Action Agent
# ---------------------------------------------------------------------------
def action_agent_node(state: AgentState) -> dict[str, Any]:
    """Execute ticket drafting, working-day calculations, or direct replies."""
    started = time.perf_counter()
    intent = state["intent"]
    user_message = state["user_message"]
    client = _get_groq_client()
    mode = "groq" if client is not None else "local_fallback"

    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: dict[str, Any] | None = None
    final_answer = ""
    action_type: str | None = None
    reason = ""

    if intent == "ticket_draft":
        action_type = "ticket_draft"
        tool_name = "draft_support_ticket"
        extracted = _heuristic_ticket_args(user_message)

        if client is not None:
            system_prompt = (
                "Extract structured support ticket fields from the user's message. "
                "Categories: 'Refund & Billing', 'Library Services', 'Academic & Notices', "
                "'IT & Portal Support', 'General Inquiry'.\n"
                'Respond ONLY with valid JSON: {"subject": "...", "category": "...", "details": "..."}'
            )
            try:
                raw = _chat_completion(
                    client=client,
                    system_prompt=system_prompt,
                    user_prompt=user_message,
                    temperature=0.0,
                    max_tokens=1024,
                )
                parsed = _extract_json(raw) or {}
                if parsed.get("subject") and parsed.get("category"):
                    extracted = {
                        "subject": str(parsed["subject"]).strip(),
                        "category": str(parsed["category"]).strip(),
                        "details": str(parsed.get("details") or user_message).strip(),
                    }
            except Exception:
                mode = "local_fallback"

        tool_input = extracted
        tool_output = draft_support_ticket(
            subject=extracted["subject"],
            category=extracted["category"],
            details=extracted["details"],
        )
        reason = "Extracted structured ticket fields and drafted ticket via draft_support_ticket()."
        final_answer = (
            f"Your support ticket draft **{tool_output['ticket_id']}** is ready for review.\n\n"
            f"- **Subject:** {tool_output['subject']}\n"
            f"- **Category:** {tool_output['category']}\n"
            f"- **Assigned Queue:** `{tool_output['assigned_queue']}`\n"
            f"- **Priority:** {tool_output['priority']} · **Status:** {tool_output['status']}\n"
            f"- **Details:** {tool_output['details']}\n\n"
            "**Next Steps:** Verify the details in the card below and attach any supporting "
            "documents (such as receipts or ID proofs) before submitting it to the assigned desk."
        )

    elif intent == "timeline_calc":
        action_type = "timeline_calc"
        tool_name = "calculate_working_days"
        extracted = _heuristic_calc_args(user_message)
        today_iso = date.today().isoformat()

        if client is not None:
            system_prompt = (
                f"Today's date is {today_iso}. Extract start_date (YYYY-MM-DD) and days (integer) "
                "from the user's message. If no start date is specified, use today's date. "
                'Respond ONLY with valid JSON: {"start_date": "YYYY-MM-DD", "days": 10}'
            )
            try:
                raw = _chat_completion(
                    client=client,
                    system_prompt=system_prompt,
                    user_prompt=user_message,
                    temperature=0.0,
                    max_tokens=1024,
                )
                parsed = _extract_json(raw) or {}
                if parsed.get("start_date") and parsed.get("days") is not None:
                    extracted = {
                        "start_date": str(parsed["start_date"]).strip(),
                        "days": int(parsed["days"]),
                    }
            except Exception:
                mode = "local_fallback"

        tool_input = extracted
        tool_output = calculate_working_days(
            start_date=extracted["start_date"],
            days=extracted["days"],
        )
        reason = "Extracted date and duration, then executed calculate_working_days()."

        if "error" in tool_output:
            final_answer = f"I couldn't complete that date calculation: {tool_output['error']}"
        else:
            final_answer = (
                f"Adding **{tool_output['working_days_added']} working days** to "
                f"**{tool_output['start_date']} ({tool_output['start_weekday']})** gives a target date of "
                f"**{tool_output['end_date']} ({tool_output['end_weekday']})**.\n\n"
                "**Breakdown:**\n"
                f"- **Start Date:** {tool_output['start_date']} ({tool_output['start_weekday']})\n"
                f"- **Working Days Added:** {tool_output['working_days_added']} business day(s)\n"
                f"- **Target Date:** {tool_output['end_date']} ({tool_output['end_weekday']})\n"
                f"- **Total Calendar Span:** {tool_output['calendar_days_span']} days\n"
                f"- **Weekends Skipped:** {tool_output['weekends_skipped']} day(s)\n\n"
                "*Note: Saturdays and Sundays are excluded. Public holidays are not factored in unless configured separately.*"
            )

    else:
        action_type = "general"
        reason = "Answered directly without invoking an external tool."
        if client is not None:
            system_prompt = (
                "You are a professional, helpful Policy Operations Assistant. "
                "Provide clear, complete, well-structured answers to every user question. "
                "Use bullet points or headings where helpful. If the user asks what you can "
                "help with, explain that you assist with policy lookups (refunds, library "
                "rules, college notices), support ticket drafting, and working-day SLA calculations."
            )
            try:
                final_answer = _chat_completion(
                    client=client,
                    system_prompt=system_prompt,
                    user_prompt=user_message,
                    temperature=0.2,
                    max_tokens=1536,
                )
            except Exception as exc:
                mode = "local_fallback"
                final_answer = (
                    f"Groq API call failed ({type(exc).__name__}: {exc}). "
                    "Verify your `GROQ_API_KEY` in `.env` and try again."
                )
        else:
            final_answer = (
                "I'm your **Multi-Agent Policy Operations Assistant** (currently running in "
                "**local fallback mode** because `GROQ_API_KEY` is not set).\n\n"
                "Here's what I can help with right now:\n"
                "- **Policy lookup:** Refund timelines & required documents, library borrowing rules, or college notices\n"
                "- **Support tickets:** Draft a structured ticket for any issue or escalation\n"
                "- **Working-day calculator:** Compute SLA deadlines excluding weekends\n\n"
                "Add `GROQ_API_KEY` to `.env` to enable live routing and synthesis with `openai/gpt-oss-120b`."
            )

    latency_sec = round(time.perf_counter() - started, 4)

    trace_entry = {
        "step": "Action Agent",
        "agent": "action_agent_node",
        "decision": action_type,
        "next_node": "END",
        "reason": reason,
        "tool": tool_name,
        "tool_input": tool_input,
        "tool_output": tool_output,
        "latency_sec": latency_sec,
        "mode": mode,
    }

    return {
        "policy_result": None,
        "action_result": tool_output,
        "action_type": action_type,
        "final_answer": final_answer,
        "agent_trace": [trace_entry],
    }


def build_graph():
    """Compile and return the 3-node LangGraph StateGraph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("router_node", router_node)
    workflow.add_node("policy_agent_node", policy_agent_node)
    workflow.add_node("action_agent_node", action_agent_node)

    workflow.add_edge(START, "router_node")
    workflow.add_conditional_edges(
        "router_node",
        route_after_router,
        {
            "policy_agent_node": "policy_agent_node",
            "action_agent_node": "action_agent_node",
        },
    )
    workflow.add_edge("policy_agent_node", END)
    workflow.add_edge("action_agent_node", END)

    return workflow.compile()


POLICY_OPS_GRAPH = build_graph()


def run_assistant(
    user_message: str,
    session_index: Optional[Any] = None,
) -> dict[str, Any]:
    """Run one turn through the compiled multi-agent LangGraph workflow."""
    initial_state: AgentState = {
        "user_message": user_message.strip(),
        "intent": "general",
        "router_reason": "",
        "final_answer": "",
        "policy_result": None,
        "action_result": None,
        "action_type": None,
        "llm_mode": "groq" if get_groq_api_key() else "local_fallback",
        "session_index": session_index,
        "agent_trace": [],
    }
    return POLICY_OPS_GRAPH.invoke(initial_state)
