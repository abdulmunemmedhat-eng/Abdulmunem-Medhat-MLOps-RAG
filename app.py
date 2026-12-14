"""Streamlit chat for the MLOps MENA assistant.

Two answerers, one UI:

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
import os
import re

import streamlit as st

from src.rag import Rag
from src.ui import STATE_STYLE, detect_state, sources_line

st.set_page_config(page_title="MLOps MENA assistant", page_icon="🤖", layout="centered")


@st.cache_resource(show_spinner=False)
def get_rag() -> Rag:
    return Rag(use_dense=False, use_static_vectors=True)


@st.cache_resource(show_spinner=False)
def get_llm():
    """The LLM answerer, or None when no key or no index for that provider."""
    if not (os.environ.get("SOVEREIGN_API_KEY") or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("PROVIDER")):
        return None
    try:
        from src.rag_llm import RagLLM
        return RagLLM()
    except Exception as exc:                      # noqa: BLE001 - fall back, never crash
        st.session_state["llm_error"] = str(exc)
        return None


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


def render_card(answer: str, state: str, arabic: bool, sources: list[dict],
                passage: str = "", mode: str = "") -> None:
    """Answer card: a coloured edge and label per state, then the sources."""
    style = STATE_STYLE.get(state, STATE_STYLE["answered"])
    label = style["ar"] if arabic else style["en"]
    align = "right" if arabic else "left"
    st.markdown(
        f'<div dir="{"rtl" if arabic else "ltr"}" style="background:{style["bg"]};'
        f'border-{"right" if arabic else "left"}:4px solid {style["border"]};'
        f'padding:12px 14px;border-radius:8px;text-align: {align};margin-bottom:6px">'
        f'<div style="font-size:0.78rem;color:{style["border"]};font-weight:600;'
        f'margin-bottom:6px">{html.escape(label)}</div>'
        f'<div style="font-size:1.05rem;line-height:1.9;white-space:pre-wrap">'
        f'{html.escape(answer)}</div></div>', unsafe_allow_html=True)
    if sources:
        line = sources_line(sources, arabic)
        st.markdown(
            f'<div dir="{"rtl" if arabic else "ltr"}" style="color:#4b5563;font-size:0.88rem;'
            f'text-align:{align};margin-bottom:4px">'
            f'{(AR["sources"] if arabic else EN["sources"])}: {html.escape(line)}</div>',
            unsafe_allow_html=True)
    if passage:
        with st.expander(AR["passage"] if arabic else EN["passage"]):
            st.markdown(f'<div dir="auto" style="line-height:1.8">{html.escape(passage[:1200])}</div>',
                        unsafe_allow_html=True)
    if mode:
        st.caption(mode)


with st.sidebar:
    st.markdown('<h3 dir="rtl" style="text-align:right;margin-bottom:0.2rem">مساعد '
                '<span dir="ltr">MLOps MENA</span></h3>', unsafe_allow_html=True)
    st.markdown('<div dir="rtl" style="text-align:right;color:#4b5563;font-size:0.85rem;'
                'margin-bottom:0.8rem">' + AR["caption"] + "</div>", unsafe_allow_html=True)
    llm = get_llm()
    if llm is not None:
        st.markdown(f'<div dir="ltr" style="font-size:0.78rem;color:#6b7280">'
                    f'{llm.provider.name} · {getattr(llm.provider, "chat_model", "")}</div>',
                    unsafe_allow_html=True)
    else:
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

    payload = None
    if llm is not None:
        try:
            res = llm.answer(prompt)
            payload = {"content": res["answer"] or "…", "state": res.get("state") or detect_state(res["answer"], res["refused"]),
                       "arabic": bool(re.search(r"[\u0600-\u06FF]", prompt)),
                       "sources": res.get("sources", [])[:3],
                       "passage": (res["hits"][0]["chunk"]["text"] if res.get("hits") else ""),
                       "mode": f'{res.get("provider", "")} · {res.get("chat_model", "")}'
                               f'{" · cached" if res.get("cached") else ""}'}
        except Exception as exc:                  # noqa: BLE001 - fall back to extractive
            st.warning(f"LLM unavailable ({exc}); answering extractively.")
            payload = None
    if payload is None:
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
                   "mode": f'extractive · page {result["page"] or "-"}'}
    with st.chat_message("assistant"):
        render_card(payload["content"], payload["state"], payload["arabic"],
                    payload["sources"], payload["passage"], payload["mode"])
    st.session_state.messages.append({"role": "assistant", **payload})
