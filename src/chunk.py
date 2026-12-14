"""Chunking from the cleaned knowledge base.

Input  data/clean_kb.jsonl   (section_title, page_number, kind, text)
Output clean/chunks.jsonl    (section, page, kind, text, context, text_norm ...)

The old pipeline chunked `clean/kb.jsonl`, which still carried the PDF's page
furniture, the pasted-again sections and the broken FAQ order. This module
chunks the cleaned records instead, so the retriever never sees a cookie banner
and a citation always points at a real section and a physical page.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .normalize import search_form

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean_kb.jsonl"
OUT = ROOT / "clean" / "chunks.jsonl"

# Bilingual labels per section. Keyed by a pattern on the document's own heading
# so a repaired title ("(فريق العمل)" instead of "( - )(فريق العمل)") still maps.
# Nothing here adds a fact: it gives the retriever the same section in Arabic,
# English and a few synonyms, so an Egyptian question can reach an English
# paragraph without a translation model.
LABELS: list[tuple[str, str, str, str]] = [
    (r"^front matter", "Cover and document header", "الغلاف وترويسة الملف", "cover title date export"),
    (r"^1\.\s*about", "About the community", "عن المجتمع ونشأته", "community free mission partners"),
    (r"^founding", "Founding and channels", "التأسيس والقنوات", "founding channels whatsapp telegram discord linkedin youtube"),
    (r"^partners", "Partners", "الشركاء", "partners zomra devisionx datacamp"),
    (r"^2\.\s*statistics", "Community size statistics", "أرقام وحجم المجتمع", "numbers members subscribers students followers statistics"),
    (r"^3\.\s*team", "Team and leadership", "فريق العمل والقيادة", "team founder director lead instructor current"),
    (r"^founder and directors", "Founder and directors", "المؤسسة والقادة", "founder director lead team instructor"),
    (r"^4\.\s*notes", "Compiled notes", "ملاحظات مجمعة", "notes action items sync"),
    (r"^paper club", "Paper club", "نادي الأوراق", "paper club research reading"),
    (r"^5\.\s*mlops mena academy", "MLOps MENA Academy", "أكاديمية MLOps MENA", "academy platform courses payment instapay vodafone cash certificates recordings"),
    (r"^speakers listed", "Academy speakers", "محاضرون في الأكاديمية", "speakers instructors"),
    (r"^6\.\s*courses", "Courses catalog", "كتالوج الكورسات", "courses catalog price duration level certificate enrollment learning paths"),
    (r"^[1-5]\.\s*(session|kubernetes)", "Course session outline", "محتوى الجلسات", "session outline topics videos hands-on"),
    (r"^7\.\s*roadmaps", "Roadmaps", "خرائط التعلم", "roadmap learning path resources phases start"),
    (r"^student guides", "Student guides", "أدلة الطلاب", "guides tools student articles"),
    (r"^8\.\s*live sessions", "Live sessions", "الجلسات المباشرة", "live sessions recordings meet youtube duration"),
    (r"^9\.\s*youtube", "YouTube channel", "قناة يوتيوب", "youtube subscribers videos playlists"),
    (r"^notable recent videos", "Notable recent videos", "أحدث الفيديوهات", "videos views"),
    (r"^10\.\s*book club", "Book club and paper club", "نادي الكتاب ونادي الأوراق", "book club paper club reading presenter"),
    (r"^book club", "Book club", "نادي الكتاب", "book club chip huyen designing machine learning systems presenter"),
    (r"^11\.\s*faq", "FAQ", "الأسئلة الشائعة", "faq questions answers background certificate contact free"),
    (r"^12\.\s*policies", "Refund policy", "سياسة الاسترداد", "refund policy cancel payment method days consultations"),
    (r"^code of conduct", "Code of conduct", "قواعد السلوك", "conduct harassment consent"),
    (r"^consultations", "Consultations", "الاستشارات", "consultation booking experts"),
    (r"^13\.\s*services", "Services for companies", "خدمات الشركات", "services companies outsourcing training delivery consulting"),
    (r"^14\.\s*upcoming", "Upcoming events", "القادم والمواعيد", "upcoming deadline workshop capstone project"),
    (r"^15\.\s*contact", "Contact", "التواصل", "contact email support"),
    (r"^appendix b", "What's new appendix", "ملحق ما الجديد", "whats new releases"),
]
COMPILED = [(re.compile(pat, re.I), en, ar, syn) for pat, en, ar, syn in LABELS]


def section_label(section: str) -> str:
    for rx, en, ar, syn in COMPILED:
        if rx.search(section or ""):
            parts = [f"Section: {en}"]
            if ar:
                parts.append(ar)
            if syn:
                parts.append(syn)
            return " | ".join(parts)
    return f"Section: {section}" if section else "Section: document"


MAX_CHARS = 1400        # ~250 tokens: one section paragraph, not a single sentence
MIN_CHARS = 220
MAX_TABLE_CHARS = 1800  # a table stays whole until this, then the header repeats
SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in SENT_SPLIT.split(text) if p and len(p.strip()) > 1]


def chunk_text(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    chunks, cur = [], ""
    for sent in split_sentences(text):
        if cur and len(cur) + len(sent) + 1 > MAX_CHARS:
            chunks.append(cur.strip())
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur.strip())
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHARS // 2:
        chunks[-2] = chunks[-2] + " " + chunks.pop()
    return chunks


def _make(chunks: list[dict], section: str, page: int, pages: list[int], kind: str, piece: str) -> None:
    context = f"[{section_label(section)} | Page: {page}]"
    chunks.append({
        "chunk_id": f"c{len(chunks):03d}",
        "section": section,
        "page": page,
        "pages": pages,
        "kind": kind,
        "text": piece,
        "context": context,
        "section_label": section_label(section),
        "text_index": f"{context} {piece}",
        "text_norm": search_form(f"{context} {piece}"),
    })


def _table_pieces(text: str) -> list[str]:
    lines = [l for l in text.splitlines() if l.strip().startswith("|")]
    if len(lines) < 3:
        return [text] if text.strip() else []
    header, body = lines[0], lines[2:]
    pieces, cur = [], []
    for row in body:
        cur.append(row)
        if sum(len(r) + 1 for r in cur) > MAX_TABLE_CHARS:
            pieces.append("\n".join([header] + cur))
            cur = []
    if cur:
        pieces.append("\n".join([header] + cur))
    return pieces


def build() -> dict:
    records = [json.loads(line) for line in CLEAN.read_text().splitlines() if line.strip()]
    chunks: list[dict] = []
    section, buf, buf_page = "", [], None

    def flush():
        nonlocal buf
        if not buf:
            return
        text = " ".join(b["text"] for b in buf).strip()
        if len(text) >= 40 and text.lower() != section.strip().lower():
            for piece in chunk_text(text):
                _make(chunks, section, buf_page, [buf_page], "text", piece)
        buf = []

    for rec in records:
        title = rec["section_title"]
        if title != section:
            flush()
            section = title
        # the cleaned records repeat the section heading as their own record; a
        # chunk made of nothing but a heading answers nothing, so skip it
        if rec["kind"] == "text" and rec["text"].strip().lower() == title.strip().lower():
            continue
        if rec["kind"] == "table":
            flush()
            for piece in _table_pieces(rec["text"]):
                _make(chunks, section, rec["page_number"], rec.get("pages") or [rec["page_number"]],
                      "table", piece)
            continue
        # never let one chunk span pages: the citation must stay exact
        if buf and buf_page != rec["page_number"]:
            flush()
        buf_page = rec["page_number"]
        buf.append(rec)
    flush()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks))
    stats = {"records": len(records), "chunks": len(chunks),
             "sections": len({c["section"] for c in chunks}),
             "avg_chars": round(sum(len(c["text"]) for c in chunks) / max(1, len(chunks)))}
    print("chunk.build:", stats)
    return stats


if __name__ == "__main__":
    build()
