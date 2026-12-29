"""Policy lookup tool integrated with sibling `hybrid-policy-rag`.

Attempts to import and query `D:\\project\\hybrid-policy-rag\\rag_engine.py`
(`query_policy_rag(query, top_k=4, use_rerank=False)`). Falls back gracefully
to clean mock policy responses when the sibling repo, dependencies, API keys,
or search index are unavailable.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_LOCAL_PROJECT_DIR = Path(__file__).resolve().parents[1]
_RAG_REPO_DIR = Path(__file__).resolve().parents[2] / "hybrid-policy-rag"


def _load_env_files() -> None:
    """Load local and sibling `.env` files so GROQ_API_KEY and GEMINI_API_KEY resolve."""
    local_env = _LOCAL_PROJECT_DIR / ".env"
    if local_env.is_file():
        load_dotenv(dotenv_path=local_env, override=False)

    rag_env = _RAG_REPO_DIR / ".env"
    if rag_env.is_file():
        load_dotenv(dotenv_path=rag_env, override=False)


def _try_query_hybrid_rag(query: str, top_k: int = 4, use_rerank: bool = False) -> dict[str, Any] | None:
    """Query the live `hybrid-policy-rag` engine, returning None on graceful fallback."""
    if not _RAG_REPO_DIR.is_dir():
        return None

    _load_env_files()

    rag_path_str = str(_RAG_REPO_DIR)
    if rag_path_str not in sys.path:
        sys.path.insert(0, rag_path_str)

    try:
        import rag_engine
    except (ImportError, ModuleNotFoundError):
        return None

    try:
        engine = rag_engine.get_engine()

        # `ingest.STORAGE_DIR` is a relative path ("storage"); resolve it against
        # the sibling `hybrid-policy-rag` directory so index files are always found.
        if not os.path.isabs(engine.storage_dir):
            resolved_storage = _RAG_REPO_DIR / engine.storage_dir
            engine.storage_dir = str(resolved_storage)

        if not engine.has_index():
            return None

        result = rag_engine.query_policy_rag(
            query,
            top_k=top_k,
            use_rerank=use_rerank,
        )
    except (ImportError, ModuleNotFoundError, FileNotFoundError, ValueError):
        return None

    return {
        "query": str(result.get("query", query)),
        "answer": str(result.get("answer", "")),
        "grounded": bool(result.get("grounded", False)),
        "citations": list(result.get("citations") or []),
        "latency_sec": round(float(result.get("latency_sec", 0.0)), 4),
        "source": "hybrid-policy-rag",
    }

_MOCK_POLICIES: list[dict[str, Any]] = [
    {
        "id": "refund-timeline",
        "keywords": (
            "refund",
            "reimbursement",
            "timeline",
            "fee refund",
            "cancel",
            "cancellation",
            "withdrawal",
            "document",
            "receipt",
            "bank details",
            "tuition",
        ),
        "answer": (
            "### Refund Timeline & Required Documents\n\n"
            "**Processing Timeline:**\n"
            "- Approved refund requests are processed within **7–10 working days** after "
            "complete document verification by the Accounts Office.\n"
            "- The timeline starts on the **next working day** after all documents are "
            "verified (weekends and public holidays are excluded).\n"
            "- Bank settlement (NEFT/IMPS) may take an additional **1–2 banking days** "
            "to reflect in your account.\n\n"
            "**Required Documents:**\n"
            "1. Completed **Refund Request Form (Form RF-02)**.\n"
            "2. **Original fee payment receipt** or online transaction confirmation.\n"
            "3. **Cancelled cheque** or **bank passbook front page** clearly showing the "
            "account holder name, account number, and IFSC code.\n"
            "4. **Department Head approval** (required for mid-term withdrawals).\n"
            "5. Copy of **student ID card** for identity verification.\n\n"
            "**Important Notes:**\n"
            "- Refunds are issued **only via bank transfer (NEFT/IMPS)** to the student's "
            "or guardian's registered account; cash refunds are not permitted.\n"
            "- Incomplete applications are placed on hold until missing documents are uploaded."
        ),
        "citations": [
            {
                "source": "student_refund_policy_2026.pdf",
                "section": "Section 3.2 — Refund Processing Timeline",
                "page": 4,
            },
            {
                "source": "student_refund_policy_2026.pdf",
                "section": "Section 3.4 — Required Supporting Documents",
                "page": 5,
            },
        ],
    },
    {
        "id": "library-rules",
        "keywords": (
            "library",
            "book",
            "borrow",
            "borrowing",
            "fine",
            "overdue",
            "late fee",
            "renewal",
            "renew",
            "lost book",
            "reading room",
            "hours",
            "rule",
            "rules",
        ),
        "answer": (
            "### Central Library Rules & Fines\n\n"
            "**Borrowing Limits & Loan Period:**\n"
            "- **Undergraduate students:** Up to **4 books** for **14 calendar days**.\n"
            "- **Postgraduate students:** Up to **6 books** for **21 calendar days**.\n"
            "- Reference books, journals, and rare editions are for **in-library reading only**.\n\n"
            "**Renewals:**\n"
            "- Up to **2 online renewals** are allowed per book, provided no reservation/hold "
            "has been placed by another member.\n\n"
            "**Overdue Fines:**\n"
            "- **Days 1–7 overdue:** ₹5 per book per day.\n"
            "- **Day 8 onwards:** ₹10 per book per day.\n"
            "- Borrowing privileges are temporarily paused if unpaid fines exceed ₹200.\n\n"
            "**Lost or Damaged Books:**\n"
            "- Must be replaced with the **latest edition** of the same title, or settled at "
            "current replacement cost plus a **₹200 processing fee**.\n\n"
            "**Operating Hours & Conduct:**\n"
            "- **Monday–Saturday:** 8:00 AM – 9:00 PM (extended to **11:00 PM** during "
            "end-semester examinations).\n"
            "- Maintain silence in reading zones, keep phones on silent mode, and carry a "
            "valid student ID card for entry and issue/return."
        ),
        "citations": [
            {
                "source": "central_library_handbook.pdf",
                "section": "Chapter 2 — Loan Limits, Renewals & Fines",
                "page": 7,
            },
            {
                "source": "central_library_handbook.pdf",
                "section": "Appendix A — Reading Room & Operating Hours",
                "page": 19,
            },
        ],
    },
    {
        "id": "college-notices",
        "keywords": (
            "notice",
            "notices",
            "circular",
            "announcement",
            "exam",
            "examination",
            "semester",
            "schedule",
            "attendance",
            "holiday",
            "deadline",
            "registration",
            "scholarship",
            "id card",
        ),
        "answer": (
            "### Latest Official College Notices\n\n"
            "1. **Notice #2026-114 — Examination Registration**\n"
            "   - Regular and backlog exam registration closes **5 working days** before "
            "the published exam start date.\n"
            "   - Late submissions carry a **₹500 surcharge** during the 48-hour grace window. "
            "No forms are accepted after the grace window closes.\n\n"
            "2. **Notice #2026-118 — Minimum Attendance Requirement**\n"
            "   - Students must maintain at least **75% attendance** per course to sit for "
            "end-semester examinations.\n"
            "   - Medical condonation requests require a certified hospital document submitted "
            "within **7 days** of returning to campus.\n\n"
            "3. **Notice #2026-121 — Scholarship Renewal Verification**\n"
            "   - Merit-cum-Means renewal forms are being verified at the **Student Welfare "
            "Desk (Room 104)** from **10:00 AM – 3:00 PM, Monday to Friday**.\n"
            "   - Bring your latest grade sheet, income certificate, and student ID card."
        ),
        "citations": [
            {
                "source": "college_notice_2026_114.pdf",
                "section": "Examination Cell Circular",
                "page": 1,
            },
            {
                "source": "college_notice_2026_118.pdf",
                "section": "Academic Attendance Directive",
                "page": 1,
            },
            {
                "source": "college_notice_2026_121.pdf",
                "section": "Student Welfare Scholarship Schedule",
                "page": 1,
            },
        ],
    },
]


def _score_policy(query_lower: str, keywords: tuple[str, ...]) -> int:
    """Count keyword matches for simple deterministic mock routing."""
    return sum(1 for kw in keywords if kw in query_lower)


def lookup_policy(
    query: str,
    session_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve a grounded policy answer using session PDFs, `hybrid-policy-rag`, or mock fallback.

    When `session_index` is active (user uploaded PDFs in the current session),
    it is searched first; if ungrounded there, the default `hybrid-policy-rag`
    index is checked seamlessly as a combined fallback.

    Returns:
        dict with schema:
        {
            "query": str,
            "answer": str,
            "grounded": bool,
            "citations": list,
            "latency_sec": float,
            "source": "session-uploaded-pdf" | "hybrid-policy-rag" | "mock-fallback",
        }
    """
    cleaned_query = (query or "").strip()

    if session_index and session_index.get("chunks"):
        try:
            from tools.session_rag import query_session_rag

            session_result = query_session_rag(cleaned_query, session_index, top_k=6)
            if session_result.get("grounded"):
                return session_result

            # Check default KB if the uploaded PDFs did not contain the answer.
            default_result = _try_query_hybrid_rag(cleaned_query, top_k=4, use_rerank=False)
            if default_result is not None and default_result.get("grounded"):
                return default_result

            return session_result
        except Exception as exc:
            # If live session querying fails (e.g., missing API key), fall through cleanly
            # or report clearly when no default index is available.
            default_result = _try_query_hybrid_rag(cleaned_query, top_k=4, use_rerank=False)
            if default_result is not None:
                return default_result
            return {
                "query": cleaned_query,
                "answer": f"Could not query the uploaded PDF index: {type(exc).__name__}: {exc}",
                "grounded": False,
                "citations": [],
                "latency_sec": 0.0,
                "source": "session-uploaded-pdf",
            }

    live_result = _try_query_hybrid_rag(cleaned_query, top_k=4, use_rerank=False)
    if live_result is not None:
        return live_result

    start_time = time.perf_counter()
    query_lower = cleaned_query.lower()

    best_match: dict[str, Any] | None = None
    best_score = 0

    for entry in _MOCK_POLICIES:
        score = _score_policy(query_lower, entry["keywords"])
        if score > best_score:
            best_score = score
            best_match = entry

    if best_match and best_score > 0:
        answer = best_match["answer"]
        grounded = True
        citations = list(best_match["citations"])
    else:
        answer = (
            "I could not find a verified policy entry matching that question in the "
            "current mock knowledge base. Supported demo topics include **refund "
            "timelines & required documents**, **library rules**, and **college notices**. "
            "You can also ask me to draft a support ticket for escalation."
        )
        grounded = False
        citations = []

    latency_sec = round(time.perf_counter() - start_time, 4)

    return {
        "query": cleaned_query,
        "answer": answer,
        "grounded": grounded,
        "citations": citations,
        "latency_sec": latency_sec,
        "source": "mock-fallback",
    }
