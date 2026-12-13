"""Chunking: section-aware chunks that keep the section title and page number."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .normalize import search_form

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "clean" / "kb.jsonl"
OUT = ROOT / "clean" / "chunks.jsonl"

# Bilingual labels for the document's own sections, written from the headings in
# the file. Nothing here adds a fact: it only gives the retriever the same
# section in Arabic, English and a few synonyms, so an Egyptian question can
# reach an English paragraph without a translation model.
SECTION_LABELS = {
    "Front matter": ("Cover and document header", "الغلاف وترويسة الملف", "cover title date export"),
    "1. About the community / عن المجتمع": ("About the community", "عن المجتمع ونشأته", "community free mission partners"),
    "Founding": ("Founding and channels", "التأسيس والقنوات", "founding channels whatsapp telegram discord linkedin youtube"),
    "Partners": ("Partners", "الشركاء", "partners zomra devisionx datacamp"),
    "2. Statistics - community size () (الأرقام)": ("Community size statistics", "أرقام وحجم المجتمع", "numbers members subscribers students followers statistics"),
    "Founder and directors": ("Founder and directors", "المؤسسة والقادة", "founder director lead team instructor"),
    "4. Notes - content sync (compiled notes, format: action items)": ("Compiled notes", "ملاحظات مجمعة", "notes action items"),
    "PAPER CLUB:": ("Paper club", "نادي الأوراق", "paper club research reading"),
    "5. MLOps MENA Academy - academy.mlopsmena.com": ("MLOps MENA Academy", "أكاديمية MLOps MENA", "academy platform courses payment instapay vodafone cash certificates recordings"),
    "Speakers listed on the academy": ("Academy speakers", "محاضرون في الأكاديمية", "speakers instructors"),
    "6. Courses (catalog, December 2026)": ("Courses catalog", "كتالوج الكورسات", "courses catalog price duration level certificate enrollment"),
    "6. Courses (DUPLICATE paste - from the Arabic page?)": ("Courses catalog (Arabic paste)", "كتالوج الكورسات نسخة عربية", "courses learning paths recordings"),
    "7. Roadmaps / خرائط التعلم": ("Roadmaps", "خرائط التعلم", "roadmap learning path resources phases start"),
    "Student guides": ("Student guides", "أدلة الطلاب", "guides tools student articles"),
    "8. Live sessions": ("Live sessions", "الجلسات المباشرة", "live sessions recordings meet youtube duration"),
    "9. YouTube channel - MLOps MENA Community": ("YouTube channel", "قناة يوتيوب", "youtube subscribers videos playlists"),
    "Notable recent videos": ("Notable recent videos", "أحدث الفيديوهات", "videos views"),
    "Book Club": ("Book club", "نادي الكتاب", "book club chip huyen designing machine learning systems presenter"),
    "11. FAQ / الأسئلة الشائعة": ("FAQ", "الأسئلة الشائعة", "faq questions answers background certificate contact"),
    "12. Policies - Refunds ( )(سياسة الاسترداد)": ("Refund policy", "سياسة الاسترداد", "refund policy cancel payment method days"),
    "12. Policies - Refunds (pasted again from Arabic page)": ("Refund policy Arabic paste", "سياسة الاسترداد نسخة عربية", "refund cancel payment"),
    "Code of conduct (summary)": ("Code of conduct", "قواعد السلوك", "conduct harassment consent"),
    "Consultations": ("Consultations", "الاستشارات", "consultation booking experts"),
    "13. Services for companies ( )(الخدمات للشركات)": ("Services for companies", "خدمات الشركات", "services companies outsourcing training delivery consulting"),
    "14. Upcoming": ("Upcoming events", "القادم والمواعيد", "upcoming deadline workshop capstone project"),
    "15. Contact": ("Contact", "التواصل", "contact email support"),
    "Appendix B - Website \"What's new\" (mlopsmena.com), newest first": ("What's new appendix", "ملحق ما الجديد", "whats new releases"),
    "Appendix C - Glossary (irrelevant to the community, left from a": ("Glossary appendix", "ملحق المصطلحات", "glossary rag bm25 chunking embedding"),
}


def section_label(section: str) -> str:
    """The bilingual label for a section, or the heading itself when unknown."""
    en, ar, syn = SECTION_LABELS.get(section, (section, "", ""))
    parts = [f"Section: {en}"]
    if ar:
        parts.append(ar)
    if syn:
        parts.append(syn)
    return " | ".join(parts)


MAX_CHARS = 1400      # ~250 tokens: one section paragraph, not a single sentence
MIN_CHARS = 220
MAX_TABLE_CHARS = 1800  # a table stays whole until this, then the header repeats
SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENT_SPLIT.split(text) if p and p.strip()]
    return [p for p in parts if len(p) > 1]


def chunk_text(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    sentences, chunks, cur = split_sentences(text), [], ""
    for sent in sentences:
        if cur and len(cur) + len(sent) + 1 > MAX_CHARS:
            chunks.append(cur.strip())
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur.strip())
    # merge a short tail into the previous chunk
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHARS // 2:
        chunks[-2] = chunks[-2] + " " + chunks.pop()
    return chunks


def build() -> dict:
    blocks = [json.loads(line) for line in CLEAN.read_text().splitlines() if line.strip()]
    # a line that shows up on more than half the pages is a running header or
    # footer, not content: it tells the retriever nothing and matches everything
    def _sig(text: str) -> str:
        return re.sub(r"[^0-9a-z\u0621-\u064a]+", "", text.lower())[:80]

    pages_all = {b["page"] for b in blocks}
    seen_on: dict[str, set] = {}
    for b in blocks:
        if b["kind"] == "heading":
            continue
        seen_on.setdefault(_sig(b["text"]), set()).add(b["page"])
    limit = max(2, len(pages_all) // 2)
    boiler = {k for k, pgs in seen_on.items() if len(pgs) > limit and k}
    if boiler:
        blocks = [b for b in blocks if b["kind"] == "heading" or _sig(b["text"]) not in boiler]
    chunks: list[dict] = []
    section, section_no = "", ""
    buf: list[dict] = []

    def flush():
        nonlocal buf
        if not buf:
            return
        text = " ".join(b["text"] for b in buf).strip()
        pages = sorted({p for b in buf for p in (b["pages"] or [b["page"]])})
        if len(text) >= 15:
            for piece in chunk_text(text):
                label = section or "Front matter"
                context = f"[{section_label(label)} | Page: {pages[0]}]"
                chunks.append({
                    "chunk_id": f"c{len(chunks):03d}",
                    "section": label,
                    "section_no": section_no,
                    "page": pages[0],
                    "pages": pages,
                    "kind": "text",
                    "text": piece,
                    "context": context,
                    "section_label": section_label(label),
                    "text_index": f"{context} {piece}",
                    "text_norm": search_form(f"{context} {piece}"),
                })
        buf = []

    for block in blocks:
        if block["kind"] == "heading":
            flush()
            section_no = block["section_no"] or section_no
            section = block["text"]
            continue
        if block["kind"] == "table":
            flush()
            rows = block["rows"]
            if len(rows) < 2:
                continue
            header = [c or f"col{i+1}" for i, c in enumerate(rows[0])]
            body = rows[1:]
            groups, cur = [], []
            for row in body:
                cur.append(row)
                if sum(len(" | ".join(r)) + 1 for r in cur) > MAX_TABLE_CHARS:
                    groups.append(cur)
                    cur = []
            if cur:
                groups.append(cur)
            for group in groups:
                lines = [" | ".join(header)]
                for row in group:
                    lines.append(" | ".join((row + [""] * len(header))[:len(header)]))
                text = "\n".join(lines)
                label = section or "Front matter"
                context = f"[{section_label(label)} | Page: {block['page']}]"
                chunks.append({
                    "chunk_id": f"c{len(chunks):03d}",
                    "section": label,
                    "section_no": section_no,
                    "page": block["page"],
                    "pages": block["pages"] or [block["page"]],
                    "kind": "table",
                    "text": text,
                    "context": context,
                    "section_label": section_label(label),
                    "text_index": f"{context} {text}",
                    "text_norm": search_form(f"{context} {text}"),
                })
            continue
        if buf and buf[-1]["page"] != block["page"]:
            flush()  # never let a chunk span pages: the citation must be exact
        buf.append(block)
    flush()

    # near-duplicate sections ("pasted again from the Arabic page"): the same text
    # with a different page number still competes with itself, so keep one chunk
    # and record both pages in its metadata
    def _words(text: str) -> set[str]:
        return set(re.findall(r"[\w\u0621-\u064a]+", re.sub(r"\d+", " ", text.lower())))

    kept: list[dict] = []
    dropped = 0
    for chunk in chunks:
        words = _words(chunk["text"])
        twin = None
        for other in kept:
            if other["section"].split("(")[0].strip() != chunk["section"].split("(")[0].strip():
                continue
            o_words = _words(other["text"])
            union = words | o_words
            if union and len(words & o_words) / len(union) > 0.85:
                twin = other
                break
        if twin is None:
            kept.append(chunk)
            continue
        twin["pages"] = sorted(set(twin.get("pages", [twin["page"]])) | set(chunk.get("pages", [chunk["page"]])))
        dropped += 1
    for i, chunk in enumerate(kept):
        chunk["chunk_id"] = f"c{i:03d}"
    chunks = kept
    OUT.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks))
    return {"near_duplicates_dropped": dropped, "boilerplate_lines": len(boiler),
            "chunks": len(chunks),
            "avg_chars": round(sum(len(c["text"]) for c in chunks) / max(1, len(chunks))),
            "with_section": sum(1 for c in chunks if c["section"]),
            "pages": len({c["page"] for c in chunks})}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
