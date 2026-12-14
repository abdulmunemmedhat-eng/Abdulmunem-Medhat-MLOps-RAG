"""Streamlit chat for the MLOps MENA assistant (no-LLM branch).

One answerer, no model and no API key:

* LLM (this branch): hybrid retrieval, then an LLM writes the answer in the
  question's language with a [section — page N] citation. Needs a provider key
  in Secrets or the environment.
* Extractive fallback: the same knowledge base, the best passage quoted with its
  page. No key needed, so the demo never shows a blank page.

The three answer states are drawn differently on purpose: an answer from the
file, an item the file marks as not published, and a question outside the file.
"""
from __future__ import annotations

import html
import re

import streamlit as st

from src.rag import Rag
from src.ui import STATE_STYLE, detect_state, sources_line, unique_sources

st.set_page_config(page_title="MLOps MENA assistant", page_icon="🤖", layout="centered")


@st.cache_resource(show_spinner=False)
def get_rag() -> Rag:
    return Rag(use_dense=False, use_static_vectors=True)


AR = {
    "title": "مساعد MLOps MENA",
    "caption": "إجابات من قاعدة معرفة المجتمع، ومع كل إجابة القسم ورقم الصفحة من الملف.",
    "placeholder": "اكتب سؤالك عن المجتمع أو الكورسات أو الجلسات أو خرائط التعلّم...",
    "clear": "امسح الشات",
    "examples": "أمثلة",
    "sources": "المصادر",
    "passage": "المقطع الأصلي من الملف",
    "extractive": "إجابة استخراجية (بدون مفتاح)",
}
EN = {
    "clear": "Clear chat",
    "examples": "Examples",
    "sources": "Sources",
    "passage": "Source passage from the PDF",
}

EXAMPLES = [
    "مين مؤسسة المجتمع؟",
    "كورس MLOps Practitioner بكام؟",
    "فيه شهادة للكورس المجاني؟",
    "What is the refund policy for paid courses?",
    "How long does the Basic MLOps Engineer roadmap take?",
]

st.session_state.setdefault("messages", [])


def pick_answer(result: dict, passage: str) -> str:
    """Never answer with the section heading alone: fall through to a real sentence."""
    answer = (result.get("evidence") or result.get("answer") or "").strip()
    section = (result.get("section") or "").strip().lower()
    if answer and answer.lower() != section and len(answer) >= 40:
        return answer
    for line in passage.split("\n"):
        line = line.strip()
        if len(line) >= 40 and line.lower() != section:
            return line
    # nothing long enough: show the passage body rather than a bare heading
    body = " ".join(x.strip() for x in passage.split("\n") if x.strip() and x.strip().lower() != section)
    return body[:400] or answer or passage[:300]


def _direction(text: str) -> str:
    return "rtl" if re.search(r"[\u0600-\u06FF]", text) else "ltr"


CITATION = re.compile(r"\[([^\[\]]{2,120}?—\s*page\s*\d+)\]|\[([^\[\]]{2,120}?—\s*صفحة\s*\d+)\]")


SECTION_NUMBER = re.compile(r"^\s*\d+(?:\.\d+)*\s*[\.\)\-–]?\s*")
# the trailing '.' belongs to the run: left outside, an RTL paragraph pushes it
# to the wrong end of the line
# A run is a maximal stretch of one script. Splitting only at script boundaries
# keeps Arabic words whole; each run gets its own isolated box so the browser
# cannot re-order a Latin name inside an Arabic sentence.
SCRIPT_RUN = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]"
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\u064B-\u0652 0-9.,:()\-]*"
    r"|[A-Za-z][A-Za-z0-9&.\-_/ ]*[A-Za-z0-9.]")


def strip_section_number(section: str) -> str:
    """'2. Statistics - community size' -> 'Statistics - community size'."""
    return SECTION_NUMBER.sub("", (section or "").strip()).strip()


def isolate_latin(text: str) -> str:
    """Wrap Latin runs in an isolated span: in an RTL paragraph a bare ')' jumps
    to the wrong side of the name."""
    out, last = [], 0
    for match in SCRIPT_RUN.finditer(text):
        piece = match.group(0)
        if not piece.strip():
            continue
        out.append(html.escape(text[last:match.start()]))
        direction = "rtl" if re.search(r"[\u0600-\u06FF]", piece) else "ltr"
        out.append(f'<span dir="{direction}" style="unicode-bidi:isolate">'
                   + html.escape(piece) + "</span>")
        last = match.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def cited_sources(sources: list[dict], citations: list[str]) -> list[dict]:
    """Only the passages the answer cites; if nothing matches, the citations
    themselves, so the list never points at an uncited section."""
    if not citations:
        return unique_sources(sources, 1)
    picked = []
    for cite in citations:
        m = re.search(r"(\d+)\s*$", cite)
        page_no = int(m.group(1)) if m else None
        match = next((src for src in sources if page_no is not None and src.get("page") == page_no), None)
        if match:
            picked.append(match)
        else:
            picked.append({"section": re.sub(r"\s*[—-]\s*(?:page|صفحة)\s*\d+\s*$", "", cite).strip(),
                           "page": page_no if page_no is not None else "-"})
    return unique_sources(picked, 3)


def split_citations(text: str) -> tuple[str, list[str]]:
    """Pull [section — page N] out of the prose so the browser cannot reorder it."""
    found = []

    def take(match):
        found.append((match.group(1) or match.group(2)).strip())
        return " "

    prose = CITATION.sub(take, text)
    prose = re.sub(r"\*\*(.+?)\*\*", r"\1", prose)
    prose = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"\1", prose)
    return re.sub(r"[ \t]{2,}", " ", prose).strip(), found


def render_card(answer: str, state: str, arabic: bool, sources: list[dict],
                passage: str = "", mode: str = "") -> None:
    """Answer card: a coloured edge and label per state, then the sources."""
    style = STATE_STYLE.get(state, STATE_STYLE["answered"])
    label = style["ar"] if arabic else style["en"]
    prose, citations = split_citations(answer or "")
    citations = list(dict.fromkeys(citations))
    sources = cited_sources(sources, citations)
    # A refusal cites nothing, and a citation with no section and no page is an empty row.
    if state == "out_of_scope":
        sources = []
    sources = [s for s in sources
               if (s.get("section") or "").strip()
               or str(s.get("page") or "").strip() not in ("", "-", "None")]
    align = "right" if arabic else "left"
    st.markdown(
        f'<div dir="{"rtl" if arabic else "ltr"}" style="background:{style["bg"]};'
        f'border-{"right" if arabic else "left"}:4px solid {style["border"]};'
        f'padding:12px 14px;border-radius:8px;text-align: {align};margin-bottom:6px">'
        f'<div style="font-size:0.78rem;color:{style["ink"]};font-weight:700;'
        f'margin-bottom:6px">{html.escape(label)}</div>'
        f'<div style="font-size:1.05rem;line-height:1.95;color:#111827;'
        f'white-space:pre-wrap;unicode-bidi:isolate;text-align:start">'
        f'{isolate_latin(prose)}</div>'
        + "</div>", unsafe_allow_html=True)
    if sources:
        head = AR["sources"] if arabic else EN["sources"]
        rows = "".join(
            f'<div dir="ltr" style="margin-top:4px;color:#1f2937;font-size:0.9rem;text-align:left">'
            f'<span style="unicode-bidi:isolate">{n}.</span> '
            f'<span style="unicode-bidi:isolate">{html.escape(strip_section_number(src.get("section", "")))}</span>'
            f'<span style="unicode-bidi:isolate;color:#4b5563"> — page '
            f'{html.escape(str(src.get("page", "-")))}</span></div>'
            for n, src in enumerate(unique_sources(sources), start=1))
        st.markdown(
            f'<div style="background:#f8fafc;border:1px solid #e5e7eb;border-radius:8px;'
            f'padding:8px 12px;margin:6px 0 4px 0">'
            f'<div dir="ltr" style="text-align:left;font-weight:700;color:#111827;'
            f'font-size:0.85rem">{head}</div>'
            f'{rows}</div>', unsafe_allow_html=True)
    if mode:
        st.caption(mode)


with st.sidebar:
    st.markdown('<h3 dir="rtl" style="text-align:right;margin-bottom:0.2rem">مساعد '
                '<span dir="ltr">MLOps MENA</span></h3>', unsafe_allow_html=True)
    st.markdown('<div dir="rtl" style="text-align:right;color:#4b5563;font-size:0.85rem;'
                'margin-bottom:0.8rem">' + AR["caption"] + "</div>", unsafe_allow_html=True)
    st.markdown(f'<div dir="rtl" style="font-size:0.78rem;color:#6b7280;text-align:right">'
                f'{AR["extractive"]}</div>', unsafe_allow_html=True)
    if st.button(AR["clear"], use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown(f"**{AR['examples']}**")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example
            st.rerun()

st.markdown('<h1 dir="rtl" style="text-align:right;font-size:2.1rem;margin-bottom:0.1rem">'
            'مساعد <span dir="ltr">MLOps MENA</span></h1>', unsafe_allow_html=True)
st.markdown('<div dir="rtl" style="text-align:right;color:#4b5563;margin-bottom:1.1rem">'
            + AR["caption"] + "</div>", unsafe_allow_html=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_card(message["content"], message.get("state", "answered"),
                        message.get("arabic", True), message.get("sources", []),
                        message.get("passage", ""), message.get("mode", ""))
        else:
            st.markdown(message["content"])

prompt = st.session_state.pop("pending", None) or st.chat_input(AR["placeholder"])
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    rag = get_rag()
    result = rag.answer(prompt, mode="extractive", answer_span="window")
    passage = next((c["text"] for c in rag.chunks if c["chunk_id"] == result.get("chunk_id")), "")
    arabic = result["lang"] == "ar"
    answer = pick_answer(result, passage)
    payload = {"content": answer,
               "state": detect_state(answer, bool(result.get("refused"))),
               "arabic": arabic,
               "sources": [{"section": result["section"], "page": result["page"]}],
               "passage": passage,
               "mode": (f'extractive · page {result["page"]}'
                        if result.get("page") else "extractive")}
    with st.chat_message("assistant"):
        render_card(payload["content"], payload["state"], payload["arabic"],
                    payload["sources"], payload["passage"], payload["mode"])
    st.session_state.messages.append({"role": "assistant", **payload})
