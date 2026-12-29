"""Action tools for ticket drafting and working-day SLA calculations."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any

VALID_CATEGORIES = {
    "Refund & Billing",
    "Library Services",
    "Academic & Notices",
    "IT & Portal Support",
    "General Inquiry",
}

_CATEGORY_QUEUE_MAP = {
    "Refund & Billing": "accounts-desk@policyops.edu",
    "Library Services": "library-help@policyops.edu",
    "Academic & Notices": "academics-cell@policyops.edu",
    "IT & Portal Support": "it-support@policyops.edu",
    "General Inquiry": "student-helpdesk@policyops.edu",
}


def _normalize_category(category: str) -> str:
    raw = (category or "").strip()
    if raw in VALID_CATEGORIES:
        return raw

    lower = raw.lower()
    if any(k in lower for k in ("refund", "fee", "bill", "payment", "reimburs")):
        return "Refund & Billing"
    if any(k in lower for k in ("library", "book", "fine", "borrow")):
        return "Library Services"
    if any(k in lower for k in ("exam", "notice", "attendance", "academic", "scholar")):
        return "Academic & Notices"
    if any(k in lower for k in ("portal", "login", "password", "wifi", "it", "email")):
        return "IT & Portal Support"
    return "General Inquiry"


def draft_support_ticket(subject: str, category: str, details: str) -> dict[str, Any]:
    """Create a structured support ticket draft ready for review and submission."""
    clean_subject = (subject or "Policy Operations Support Request").strip()
    clean_category = _normalize_category(category)
    clean_details = (details or "No additional details provided.").strip()

    ticket_id = f"OPS-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:5].upper()}"
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    urgency_terms = ("urgent", "immediately", "overdue", "stuck", "failed", "deadline", "blocked")
    combined_lower = f"{clean_subject} {clean_details}".lower()
    priority = "High" if any(term in combined_lower for term in urgency_terms) else "Normal"

    return {
        "ticket_id": ticket_id,
        "status": "Draft",
        "priority": priority,
        "subject": clean_subject,
        "category": clean_category,
        "assigned_queue": _CATEGORY_QUEUE_MAP[clean_category],
        "details": clean_details,
        "created_at": created_at,
    }


def calculate_working_days(start_date: str, days: int) -> dict[str, Any]:
    """Add business days (Monday–Friday) to a start date (YYYY-MM-DD).

    Note: Weekends (Saturday and Sunday) are excluded. Public holidays are
    not included in this standalone calculator unless a holiday calendar is supplied.
    """
    raw_date = (start_date or "").strip()
    try:
        parsed_start = date.fromisoformat(raw_date)
    except ValueError:
        return {
            "error": f"Invalid start_date '{raw_date}'. Please provide a date in YYYY-MM-DD format.",
            "start_date": raw_date,
            "working_days_requested": days,
        }

    try:
        num_days = int(days)
    except (TypeError, ValueError):
        return {
            "error": f"Invalid days value '{days}'. Please provide an integer.",
            "start_date": parsed_start.isoformat(),
            "working_days_requested": days,
        }

    if num_days < 0:
        return {
            "error": "Parameter 'days' must be a non-negative integer.",
            "start_date": parsed_start.isoformat(),
            "working_days_requested": num_days,
        }

    current = parsed_start
    counted = 0
    weekends_skipped = 0

    while counted < num_days:
        current += timedelta(days=1)
        if current.weekday() < 5:  # 0=Monday .. 4=Friday
            counted += 1
        else:
            weekends_skipped += 1

    calendar_days_span = (current - parsed_start).days

    return {
        "start_date": parsed_start.isoformat(),
        "start_weekday": parsed_start.strftime("%A"),
        "working_days_added": num_days,
        "end_date": current.isoformat(),
        "end_weekday": current.strftime("%A"),
        "calendar_days_span": calendar_days_span,
        "weekends_skipped": weekends_skipped,
        "note": "Excludes Saturdays and Sundays (public holidays not factored in).",
    }
