"""Streamlit chat for the MLOps MENA assistant.

Runs on a free CPU host: no model is downloaded at runtime, the embeddings are
committed under data/index and the answers are extractive (the optional LLM
layer stays off unless a key is configured, and no key is stored here).
"""
from __future__ import annotations

import html

import streamlit as st

from src.rag import Rag

st.set_page_config(page_title="MLOps MENA assistant", page_icon="🤖", layout="centered")


@st.cache_resource(show_spinner=False)
def get_rag() -> Rag:
    return Rag(use_dense=False, use_static_vectors=True)


AR = {
    "title": "مساعد MLOps MENA",
    "caption": "إجابات من قاعدة معرفة المجتمع، وكل إجابة معاها القسم ورقم الصفحة في الـPDF.",
    "placeholder": "اسأل عن المجتمع، الكورسات، الـroadmaps، الجلسات...",
    "clear": "امسح الشات",
    "examples": "أمثلة",
    "source": "المقطع الأصلي من الـPDF",
    "unknown": "مش عارف",
}
EN = {
    "title": "MLOps MENA assistant",
    "caption": "Answers from the community knowledge base, each one with its section and PDF page.",
    "placeholder": "Ask about the community, courses, roadmaps, sessions...",
    "clear": "Clear chat",
    "examples": "Examples",
    "source": "Source passage from the PDF",
    "unknown": "unknown",
}

EXAMPLES = [
    "مين مؤسسة مجتمع MLOps MENA؟",
    "الورشة هتكون فين؟",
    "أقدر أدفع إزاي؟",
    "What is the refund policy for paid courses?",
    "How much is the Forward Deployed Engineer course?",
]

st.session_state.setdefault("messages", [])
arabic_ui = True

with st.sidebar:
    st.markdown("### " + (AR["title"] if arabic_ui else EN["title"]))
    st.caption(AR["caption"] if arabic_ui else EN["caption"])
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
    st.markdown('<div dir="rtl" style="color:#6b7280;font-size:0.8rem">'
                'استرجاع BM25 + متجهات محسوبة مسبقًا · بدون أي مفتاح API · '
                'الإجابات مستخرجة من النص، مش مولّدة.</div>', unsafe_allow_html=True)

st.title(AR["title"])
st.caption(AR["caption"])

def render_answer(evidence: str, section: str, page, is_arabic: bool) -> None:
    """Arabic and Latin in one line needs an explicit direction, or the browser
    moves the full stop and the page number to the wrong end. The section title
    is isolated with dir="ltr" so it keeps its own order inside an RTL line."""
    direction = "rtl" if is_arabic else "ltr"
    align = "right" if is_arabic else "left"
    st.markdown(
        f'<div dir="{direction}" style="font-size:1.05rem;line-height:1.9;text-align:{align}">'
        f"{html.escape(evidence)}</div>",
        unsafe_allow_html=True)
    if section or page:
        title = f'<span dir="ltr">{html.escape(section)}</span>'
        label = (f"المصدر: {title} — صفحة {page}" if is_arabic
                 else f"Source: {html.escape(section)} — page {page}")
        st.markdown(
            f'<div dir="{"rtl" if is_arabic else "ltr"}" '
            f'style="color:#4b5563;font-size:0.9rem;margin-top:8px">{label}</div>',
            unsafe_allow_html=True)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_answer(message["content"], message.get("section", ""),
                          message.get("page"), message.get("arabic", True))
        else:
            st.markdown(message["content"])

prompt = st.session_state.pop("pending", None) or st.chat_input(AR["placeholder"])
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    rag = get_rag()
    result = rag.answer(prompt, mode="extractive")
    passage = next((c["text"] for c in rag.chunks if c["chunk_id"] == result.get("chunk_id")), "")
    is_ar = result["lang"] == "ar"
    evidence = result["answer"].partition("\n\n")[0]
    with st.chat_message("assistant"):
        render_answer(evidence, result["section"], result["page"], is_ar)
        if passage:
            with st.expander(AR["source"]):
                st.markdown(f'<div dir="auto" style="line-height:1.8">{html.escape(passage[:1200])}</div>',
                            unsafe_allow_html=True)
        st.caption(f"{result['mode']} · page {result['page'] or '-'} · {result['section'] or '-'}")
    st.session_state.messages.append({"role": "assistant", "content": evidence,
                                      "section": result["section"], "page": result["page"],
                                      "arabic": is_ar})
