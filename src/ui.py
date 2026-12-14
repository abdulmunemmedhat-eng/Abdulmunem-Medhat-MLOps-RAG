"""Presentation helpers shared by the Streamlit app and the tests.

Kept out of app.py so the state logic (answered / unpublished / out of scope) can
be tested without starting a server.
"""
from __future__ import annotations

import re

CHANNEL_WORDS = ("discord", "whatsapp", "telegram", "hello@mlopsmena", "academy.mlopsmena.com/en/contact")


def detect_state(answer: str, refused: bool) -> str:
    """answered | unpublished | out_of_scope, decided from the answer text."""
    text = answer or ""
    if refused:
        return "out_of_scope"
    if re.search(r"غير منشور|غير معلن|مش منشور|not (?:yet )?published|not announced", text, re.I):
        return "unpublished"
    return "answered"


STATE_STYLE = {
    "answered": {"bg": "#f0fdf4", "border": "#15803d", "ink": "#14532d",
                 "ar": "من الملف", "en": "from the file"},
    "unpublished": {"bg": "#fffbeb", "border": "#b45309", "ink": "#78350f",
                    "ar": "غير منشور في البيانات",
                    "en": "not published in the data"},
    "out_of_scope": {"bg": "#f3f4f6", "border": "#4b5563", "ink": "#1f2937",
                     "ar": "برّه نطاق الملف",
                     "en": "outside the knowledge base"},
}


def has_channel(answer: str) -> bool:
    low = (answer or "").lower()
    return any(w in low for w in CHANNEL_WORDS)


def sources_line(sources: list[dict], arabic: bool) -> str:
    """'المصادر: قسم — صفحة N' for each retrieved passage."""
    parts = []
    for src in sources:
        section = src.get("section", "")
        page = src.get("page", "-")
        parts.append(f"{section} — صفحة {page}" if arabic else f"{section} — page {page}")
    return (" · ".join(parts)) if parts else ""


def unique_sources(sources: list[dict], limit: int = 3) -> list[dict]:
    """One row per (section, page): the same passage can be retrieved twice."""
    seen, out = set(), []
    for src in sources:
        key = ((src.get("section") or "").strip().lower(), src.get("page"))
        if key in seen:
            continue
        seen.add(key)
        out.append(src)
        if len(out) >= limit:
            break
    return out
