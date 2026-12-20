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

from .junkfilter import BULLET, NUMBERING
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


MAX_CHARS = 900         # the most one chunk may carry: a section piece, not a section
TARGET_CHARS = 600      # where a piece is closed when the next unit would overflow it
MIN_CHARS = 200         # a piece smaller than this is glued to the one before it
MAX_TABLE_CHARS = 900   # a table stays whole until this, then the header repeats
SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")
# A Q/A pair is one logical unit: the FAQ is 21 questions in one record, and read
# as a single chunk none of them could win a retrieval on its own.  The split is
# *before* each question line, so a block is one question and its answer.
QA_SPLIT = re.compile(r"\n(?=(?:Q|س)\s*[:.])")
Q_LINE = re.compile(r"^(?:Q|س)\s*[:.]", re.I)
A_LINE = re.compile(r"^(?:A|ج)\s*[:.]", re.I)


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in SENT_SPLIT.split(text) if p and len(p.strip()) > 1]


# ---------------------------------------------------------------- line breaks
#
# A PDF line break that falls inside a sentence leaves the line with no terminal
# punctuation and the rest of the sentence on the line below it.  Read as two
# units, the first half is a cut-off fragment: it cannot be quoted as an answer,
# and when it happens to hold the question's words it competes with the sentence
# that actually answers ("...don't share session links or" against "paid content
# outside the course.").  Such a line is not a unit of its own - glued to the
# line below it, the sentence is whole again.
#
# The rule has to be narrow, because every list item, heading and table row in
# this corpus also ends without a period.  A line is only a cut when the line
# below continues it: it starts in lowercase, or the line ends on a joining word,
# or it ends on a hyphen the PDF put there.
TERMINAL_PUNCT = re.compile(r"[.!?؟:;،,…\"'»\)\]]\s*$")
JOINING = set("""the a an of to in on at by with for from and or but not no is are was were be been
that this these those as if than then when which who whom whose your their its our my his her you we they it
into over under about more less any some all each every per via using between within without during after
before up out so such both other another only also just same very can could will would should may might must
do does did has have had""".split())
AR_JOINING = set("""من في علي على عن الي إلى مع ان أن إن ما لا او أو و ثم بعد قبل خلال حسب حتي حتى بين لكل
التي الذي اللي هو هي هم كل بعض غير عند لدي""".split())
LAST_WORD = re.compile(r"([A-Za-z\u0600-\u06FF]+)\s*$")
STARTS_LOWER = re.compile(r"^[a-z]")
TRAILING_HYPHEN = re.compile(r"(?<!-)-(?!-)\s*$")


def _heading_shaped(line: str) -> bool:
    """A short line with no punctuation is a heading or a label, not half a
    sentence: it is a unit of its own whatever the line below it looks like."""
    return len(line) <= 60 and len(line.split()) <= 6 and not re.search(r"[.,;:]", line)


def _cut_by_line_break(line: str, nxt: str) -> bool:
    """Did the PDF's line break cut this sentence, with `nxt` its continuation?"""
    line, nxt = line.strip(), nxt.strip()
    if not line or not nxt or TERMINAL_PUNCT.search(line):
        return False
    if "|" in line or "|" in nxt:                    # a table row is a row
        return False
    if BULLET.match(nxt) or Q_LINE.match(nxt) or A_LINE.match(nxt) or NUMBERING.match(nxt):
        return False
    if _heading_shaped(line) or _heading_shaped(nxt):
        return False
    last = LAST_WORD.search(line)
    word = last.group(1).lower() if last else ""
    if STARTS_LOWER.match(nxt) and word:
        # "…and community support are free; community content" + "is never paywalled."
        return True
    if word in JOINING or word in AR_JOINING:
        # "…ب InstaPay أو" + "Vodafone Cash" - only when the line below does not
        # open a new capitalised sentence
        return not re.match(r"^[A-Z][a-z]", nxt)
    if TRAILING_HYPHEN.search(line):
        return True
    return False


def glue_cut_lines(lines: list[str]) -> list[str]:
    """Join every line the PDF cut in half to the line that continues it."""
    out: list[str] = []
    for line in lines:
        if out and _cut_by_line_break(out[-1], line):
            out[-1] = f"{out[-1].rstrip()} {line.lstrip()}"
        else:
            out.append(line)
    return out


def logical_units(text: str) -> list[str]:
    """The document's own pieces: a Q/A pair, a bullet, a note line, a paragraph.

    A chunk is built from whole units, never from the middle of one, so the section
    a piece belongs to keeps its meaning when it is retrieved alone.

    A Q/A pair is the unit, not the question line and the answer line: the old
    split walked the FAQ line by line, so "Q: Do I need an ML background?" could
    end one chunk while its answer opened the next, and a retriever that found the
    question had nothing to quote.
    """
    units: list[str] = []
    pending = ""                       # a question whose answer is in the next block
    for block in QA_SPLIT.split(text):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if pending:
            lines[0] = f"{pending}\n{lines[0]}"
            pending = ""
        if Q_LINE.match(lines[0]):
            question = lines[0]
            answer = [line for line in lines[1:] if not Q_LINE.match(line)]
            if answer:
                units.append("\n".join([question] + answer))
            else:                       # a question with no answer here: keep it with the next
                pending = question
            continue
        units.extend(lines)
    if pending:
        units.append(pending)
    return units


def _qa_parts(unit: str) -> list[str] | None:
    """Split an oversized Q/A unit inside the answer only, question repeated.

    Returns None when the unit is not a Q/A pair.  Every part keeps the question
    line on top, so a part read on its own still says what it answers, and no
    part ever cuts a sentence in half.
    """
    lines = unit.split("\n")
    if not lines or not Q_LINE.match(lines[0]):
        return None
    question, answer = lines[0], "\n".join(lines[1:]).strip()
    if not answer:
        return [question]
    parts, cur = [], ""
    for sent in split_sentences(answer):
        if cur and len(question) + len(cur) + len(sent) + 2 > TARGET_CHARS:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    # every part carries the question, and the answer marker, so a part read on
    # its own still reads as one question and its answer
    return [f"{question}\nA: {part}" if i else f"{question}\n{part}"
            for i, part in enumerate(parts)]


def _split_long(unit: str) -> list[str]:
    """One unit longer than a chunk: pack its sentences, keep them in order."""
    if len(unit) <= MAX_CHARS:
        return [unit]
    qa = _qa_parts(unit)
    if qa is not None:
        return qa                     # a Q/A unit is cut inside the answer only
    out, cur = [], ""
    for sent in split_sentences(unit):
        if cur and len(cur) + len(sent) + 1 > TARGET_CHARS:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_text(text: str) -> list[str]:
    """Split one section's text into pieces of at most MAX_CHARS, unit by unit.

    The old rule only cut a section above 1400 characters, so a whole section (the
    FAQ, the courses catalogue, the academy page) became one vector: a question about
    one line in it competed with every other line in the same embedding.
    """
    pieces, cur = [], ""
    for unit in logical_units(text):
        for part in _split_long(unit):
            if cur and len(cur) + len(part) + 1 > TARGET_CHARS:
                pieces.append(cur)
                cur = part
            else:
                cur = f"{cur}\n{part}" if cur else part
    if cur:
        pieces.append(cur)
    if len(pieces) > 1 and len(pieces[-1]) < MIN_CHARS // 2:
        last = pieces.pop()          # a stub piece is glued to the one before it
        pieces[-1] = pieces[-1] + "\n" + last
    return pieces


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
        text = "\n".join(b["text"] for b in buf).strip()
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
