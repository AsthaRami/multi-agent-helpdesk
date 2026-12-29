"""Policy lookup tool integrated with built-in KB (`storage/` or `hybrid-policy-rag`).

Works both locally (sibling `../hybrid-policy-rag`) and on Streamlit Cloud
(in-repo `./storage` or `./hybrid-policy-rag/storage`) using relative paths
only — no hardcoded drive paths. Falls back gracefully to mock responses if
neither the KB index nor required API keys are available.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

from tools.config import (
    get_gemini_api_key,
    get_groq_api_key,
    load_runtime_secrets,
    resolve_kb_storage_dir,
    resolve_rag_repo_dir,
)

_CITATION_PATTERN = re.compile(r"\(([^()]+?\.pdf)\s*,\s*Page\s*(\d+)\)", re.IGNORECASE)
_NOT_FOUND_SENTINEL = "I could not find this information in the provided documents."
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if",
    "in", "into", "is", "it", "no", "not", "of", "on", "or", "such", "that",
    "the", "their", "then", "there", "these", "they", "this", "to", "was",
    "will", "with", "from", "have", "has", "had", "been", "were", "can",
    "could", "would", "should", "may", "might", "must", "shall", "do", "does",
    "did", "about", "what", "which", "who", "when", "where", "why", "how",
})


def _tokenize_kb(text: str, use_v2: bool = True) -> list[str]:
    if not use_v2:
        return (text or "").lower().split()
    tokens = _TOKEN_PATTERN.findall((text or "").lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered if filtered else tokens


def _query_local_storage_directly(
    query: str,
    storage_dir: Path,
    top_k: int = 4,
    rrf_k: int = 60,
    alpha: float = 0.5,
) -> dict[str, Any] | None:
    """Query a `hybrid-policy-rag` storage folder directly without needing `rag_engine.py`."""
    gemini_key = get_gemini_api_key()
    groq_key = get_groq_api_key()
    if not gemini_key or not groq_key:
        return None

    t_start = time.perf_counter()
    try:
        import faiss
        import numpy as np
        from google import genai
        from groq import Groq

        index = faiss.read_index(str(storage_dir / "faiss.index"))
        with open(storage_dir / "chunks.pkl", "rb") as f:
            chunks = pickle.load(f)
        with open(storage_dir / "bm25.pkl", "rb") as f:
            bm25 = pickle.load(f)

        meta: dict[str, Any] = {}
        meta_path = storage_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    total = len(chunks)
    if total == 0:
        return None

    is_cosine = meta.get("metric", "l2") == "cosine"
    use_v2 = meta.get("tokenizer", "whitespace_v1") != "whitespace_v1"
    embedding_model = str(meta.get("embedding_model", "gemini-embedding-001"))
    pool_k = min(max(top_k * 3, 12), total)

    try:
        genai_client = genai.Client(api_key=gemini_key)
        emb = genai_client.models.embed_content(model=embedding_model, contents=query)
        q_vec = np.array([emb.embeddings[0].values], dtype="float32")
        if is_cosine:
            faiss.normalize_L2(q_vec)
        _, raw_indices = index.search(q_vec, pool_k)

        faiss_ranks: dict[int, int] = {}
        rank_c = 1
        for idx in raw_indices[0].tolist():
            if idx == -1 or idx >= total:
                continue
            faiss_ranks[idx] = rank_c
            rank_c += 1

        q_tokens = _tokenize_kb(query, use_v2=use_v2)
        bm25_all = bm25.get_scores(q_tokens)
        sorted_bm25 = np.argsort(bm25_all)[::-1]
        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}
        rank_c = 1
        for idx in sorted_bm25.tolist():
            score = float(bm25_all[idx])
            if score <= 0.0 and rank_c > top_k:
                break
            bm25_ranks[idx] = rank_c
            bm25_scores[idx] = score
            rank_c += 1
            if rank_c > pool_k:
                break

        rrf_scores: dict[int, float] = {}
        for idx in set(faiss_ranks) | set(bm25_ranks):
            val = 0.0
            if idx in faiss_ranks:
                val += alpha / (rrf_k + faiss_ranks[idx])
            if idx in bm25_ranks and bm25_scores.get(idx, 0.0) > 0.0:
                val += (1.0 - alpha) / (rrf_k + bm25_ranks[idx])
            if val > 0.0:
                rrf_scores[idx] = val

        ordered = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
        sources = []
        for idx in ordered:
            item = dict(chunks[idx])
            item["rrf_score"] = round(rrf_scores[idx], 5)
            sources.append(item)

        if not sources:
            return {
                "query": query,
                "answer": _NOT_FOUND_SENTINEL,
                "grounded": False,
                "citations": [],
                "latency_sec": round(time.perf_counter() - t_start, 2),
                "source": "hybrid-policy-rag",
            }

        context_text = "\n\n".join(
            f"[Source {i}: {c.get('source', 'unknown.pdf')} | Page {c.get('page', 1)}]\n{c.get('text', '')}"
            for i, c in enumerate(sources, start=1)
        )
        system_prompt = (
            "You are a helpful, citation-grounded Document & Operations Assistant. "
            "Answer the user's question using the provided documents "
            "(knowledge base or user-uploaded PDF).\n"
            "Rules:\n"
            "1. Answer clearly using any relevant facts found in the retrieved chunks, "
            "even if the document is a report, resume, notice, or handbook rather than a formal policy.\n"
            "2. Every factual claim must include an exact inline citation formatted as "
            "(filename.pdf, Page X) matching the source labels in the context.\n"
            "3. Do NOT use raw HTML tags like `<br>` inside Markdown tables. Use clean headings + bullet points or concise comma-separated text inside cells.\n"
            f"4. Only respond with '{_NOT_FOUND_SENTINEL}' if the chunks truly do not contain the answer."
        )

        groq_client = Groq(api_key=groq_key)
        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        completion = groq_client.chat.completions.create(
            model=model_name,
            temperature=0.1,
            max_tokens=2048,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"},
            ],
        )
        answer = (completion.choices[0].message.content or "").strip()
    except Exception:
        return None

    citations_found = _CITATION_PATTERN.findall(answer)
    is_refusal = _NOT_FOUND_SENTINEL.lower() in answer.lower()
    grounded = (not is_refusal) and len(citations_found) > 0

    return {
        "query": query,
        "answer": answer,
        "grounded": grounded,
        "citations": [
            {
                "source": str(s.get("source", "unknown.pdf")),
                "page": int(s.get("page", 1)),
                "rrf_score": float(s.get("rrf_score") or 0.0),
            }
            for s in sources
        ],
        "latency_sec": round(time.perf_counter() - t_start, 2),
        "source": "hybrid-policy-rag",
    }


def _try_query_hybrid_rag(query: str, top_k: int = 4, use_rerank: bool = False) -> dict[str, Any] | None:
    """Query live `hybrid-policy-rag` (via `rag_engine` if present, else direct storage)."""
    load_runtime_secrets()
    storage_dir = resolve_kb_storage_dir()
    rag_repo_dir = resolve_rag_repo_dir()

    if rag_repo_dir is not None:
        rag_path_str = str(rag_repo_dir)
        if rag_path_str not in sys.path:
            sys.path.insert(0, rag_path_str)

        try:
            import rag_engine

            engine = rag_engine.get_engine()
            if storage_dir is not None:
                engine.storage_dir = str(storage_dir)
            elif not os.path.isabs(engine.storage_dir):
                engine.storage_dir = str(rag_repo_dir / engine.storage_dir)

            if engine.has_index():
                result = rag_engine.query_policy_rag(
                    query,
                    top_k=top_k,
                    use_rerank=use_rerank,
                )
                return {
                    "query": str(result.get("query", query)),
                    "answer": str(result.get("answer", "")),
                    "grounded": bool(result.get("grounded", False)),
                    "citations": list(result.get("citations") or []),
                    "latency_sec": round(float(result.get("latency_sec", 0.0)), 4),
                    "source": "hybrid-policy-rag",
                }
        except (ImportError, ModuleNotFoundError, FileNotFoundError, ValueError):
            pass

    if storage_dir is not None:
        return _query_local_storage_directly(query, storage_dir, top_k=top_k)

    return None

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
