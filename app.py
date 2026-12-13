"""Streamlit chat for the MLOps MENA assistant.

Runs on a free CPU host: no model is downloaded at runtime, the embeddings are
committed under data/index and the answers are extractive (the optional LLM
layer stays off unless a key is configured, and no key is stored here).
"""
from __future__ import annotations

import html
import re

import streamlit as st

from src.rag import Rag

st.set_page_config(page_title="MLOps MENA assistant", page_icon="🤖", layout="centered")


@st.cache_resource(show_spinner=False)
def get_rag() -> Rag:
    return Rag(use_dense=False, use_static_vectors=True)


AR = {
    "title": "مساعد MLOps MENA",
    # Arabic-only wording on purpose: a Latin word inside an Arabic line is what
    # made the browser break the sentence in the wrong place.
    "caption": "إجابات من قاعدة معرفة المجتمع، ومع كل إجابة القسم ورقم الصفحة من الملف.",
    "placeholder": "اكتب سؤالك عن المجتمع أو الكورسات أو الجلسات أو خرائط التعلّم...",
    "clear": "امسح الشات",
    "examples": "أمثلة",
    "source": "المقطع الأصلي من الملف",
    "unknown": "مش عارف",
}
EN = {
    "title": "MLOps MENA assistant",
    "caption": "Answers from the community knowledge base, each one with its section and page.",
    "placeholder": "Ask about the community, courses, roadmaps or sessions...",
    "clear": "Clear chat",
    "examples": "Examples",
    "source": "Source passage from the PDF",
    "unknown": "unknown",
}

EXAMPLES = [
    "مين مؤسسة المجتمع؟",
    "الورشة هتكون فين؟",
    "أقدر أدفع إزاي؟",
    "What is the refund policy for paid courses?",
    "How much is the Forward Deployed Engineer course?",
]

st.session_state.setdefault("messages", [])
arabic_ui = True

with st.sidebar:
    st.markdown('<h3 dir="rtl" style="text-align:right;margin-bottom:0.2rem">مساعد '
                '<span dir="ltr">MLOps MENA</span></h3>', unsafe_allow_html=True)
    st.markdown('<div dir="rtl" style="text-align:right;color:#4b5563;font-size:0.85rem;'
                'margin-bottom:0.8rem">' + AR["caption"] + "</div>", unsafe_allow_html=True)
    if st.button(AR["clear"], use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown(f"**{AR['examples']}**")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example
            st.rerun()
    st.divider()
    st.markdown('<div dir="rtl" style="color:#6b7280;font-size:0.8rem;text-align:right">'
                'الاسترجاع بكلمات مفتاحية مع متجهات محسوبة مسبقًا، بدون أي مفتاح. '
                'الإجابات مستخرجة من نص الملف، مش مولّدة.</div>', unsafe_allow_html=True)

st.markdown('<h1 dir="rtl" style="text-align:right;font-size:2.1rem;margin-bottom:0.1rem">'
            'مساعد <span dir="ltr">MLOps MENA</span></h1>', unsafe_allow_html=True)
st.markdown('<div dir="rtl" style="text-align:right;color:#4b5563;margin-bottom:1.1rem">'
            + AR["caption"] + "</div>", unsafe_allow_html=True)

def _direction(text: str) -> str:
    return "rtl" if re.search(r"[\u0600-\u06FF]", text) else "ltr"


def render_answer(evidence: str, section: str, page, is_arabic: bool,
                  note: str = "", parts: list[str] | None = None) -> None:
    """One direction per line.

    Mixing an Arabic note and an English sentence inside a single rtl div is what
    scrambled the line: the browser reordered the Latin run around the Arabic
    words. Each piece gets its own line and its own direction, and the section
    title sits on its own LTR line instead of inside the Arabic citation.
    """
    if note:
        st.markdown(
            f'<div dir="rtl" style="text-align:right;color:#6b7280;font-size:0.95rem;'
            f'margin-bottom:4px">{html.escape(note)}</div>', unsafe_allow_html=True)
    for part in parts or [evidence]:
        direction = _direction(part)
        align = "right" if direction == "rtl" else "left"
        shown = part.replace(" | ", " · ").replace("|", " · ")
        st.markdown(
            f'<div dir="{direction}" style="font-size:1.05rem;line-height:1.9;'
            f'text-align:{align};margin-bottom:2px">{html.escape(shown)}</div>',
            unsafe_allow_html=True)
    if section or page:
        if is_arabic:
            st.markdown(
                f'<div dir="rtl" style="text-align:right;color:#4b5563;font-size:0.9rem;'
                f'margin-top:8px">المصدر: صفحة {page or "-"}</div>'
                f'<div dir="ltr" style="text-align:left;color:#6b7280;font-size:0.85rem">'
                f'{html.escape(section)}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div dir="ltr" style="text-align:left;color:#4b5563;font-size:0.9rem;'
                f'margin-top:8px">Source: page {page or "-"} · {html.escape(section)}</div>',
                unsafe_allow_html=True)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_answer(message["content"], message.get("section", ""),
                          message.get("page"), message.get("arabic", True),
                          message.get("note", ""), message.get("parts"))
        else:
            st.markdown(message["content"])

prompt = st.session_state.pop("pending", None) or st.chat_input(AR["placeholder"])
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    rag = get_rag()
    # the passage window scored better than a single sentence on all four eval
    # sets (23/30 vs 21/30 on the tuning set), so it is the app default
    result = rag.answer(prompt, mode="extractive", answer_span="window")
    passage = next((c["text"] for c in rag.chunks if c["chunk_id"] == result.get("chunk_id")), "")
    is_ar = result["lang"] == "ar"
    evidence = result["evidence"] or result["answer"].partition("\n\n")[0]
    parts = result.get("evidence_parts") or [evidence]
    note = result.get("note", "")
    with st.chat_message("assistant"):
        render_answer(evidence, result["section"], result["page"], is_ar, note, parts)
        if passage:
            with st.expander(AR["source"]):
                st.markdown(f'<div dir="auto" style="line-height:1.8">{html.escape(passage[:1200])}</div>',
                            unsafe_allow_html=True)
        if is_ar:
            st.caption(f"طريقة الإجابة: استخراجية · صفحة {result['page'] or '-'}")
        else:
            st.caption(f"{result['mode']} · page {result['page'] or '-'} · {result['section'] or '-'}")
    st.session_state.messages.append({"role": "assistant", "content": evidence,
                                      "section": result["section"], "page": result["page"],
                                      "arabic": is_ar, "note": note, "parts": parts})
