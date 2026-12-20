"""Presentation helpers shared by the Streamlit app and the tests.

Kept out of app.py so the state logic (answered / unpublished / out of scope) can
be tested without starting a server.
"""
from __future__ import annotations

import re

CHANNEL_WORDS = ("discord", "whatsapp", "telegram", "hello@mlopsmena", "academy.mlopsmena.com/en/contact")


UNPUBLISHED_RE = re.compile(r"غير منشور|غير معلن|مش منشور|not (?:yet )?published|not announced", re.I)


def detect_state(answer: str, refused: bool) -> str:
    """answered | unpublished | out_of_scope.

    A card that answers from the file stays 'answered' even when it also notes one
    unpublished detail: that caveat belongs inside the answer, not in a header that
    contradicts it. 'unpublished' is only an answer with nothing but that statement.
    """
    text = (answer or "").strip()
    if refused:
        return "out_of_scope"
    if UNPUBLISHED_RE.search(text) and not re.search(r"\d", text):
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
    # both providers failed: a neutral card, not a refusal and not file text
    "model_down": {"bg": "#f9fafb", "border": "#9ca3af", "ink": "#374151",
                   "ar": "الموديل مش متاح",
                   "en": "model unavailable"},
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


def vector_banner(rag) -> dict:
    """What the sidebar says about the extractive path's vectors.

    Problem 1: the committed vectors were built from an older corpus, so
    `Rag._load_static_vectors` refused them and the app answered from BM25 alone
    without saying so. A degraded path is a fact about the answer, so it is shown:
    {"state": "bm25", "badge": <one line>, "detail": <why and how to fix>} or
    {"state": "ok", "badge": <what is loaded>, "detail": ""}.
    """
    error = getattr(rag, "vector_error", None)
    if error:
        return {
            "state": "bm25",
            "badge": "⚠️ وضع BM25 فقط: الفيكتورز مش متطابقة مع الكوربس، "
                     "فالإجابة الاستخراجية بتدور بالكلمات المفتاحية بس (من غير تشابه دلالي).",
            "detail": f"{error}\nالإصلاح: python3 tools_build_vectors.py ثم أعد تشغيل التطبيق.",
        }
    return {
        "state": "ok",
        "badge": f"فيكتورز مطابقة: {len(getattr(rag, 'chunks', []))} تشنك",
        "detail": "",
    }
