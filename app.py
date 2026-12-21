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

import hashlib
from pathlib import Path
import html
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

import streamlit as st

from src.rag import Rag, analyze
from src.ui import STATE_STYLE, detect_state, sources_line, unique_sources, vector_banner

st.set_page_config(page_title="MLOps MENA assistant", page_icon="🤖", layout="centered")


ENV_KEYS = ["PROVIDER", "SOVEREIGN_API_KEY", "SOVEREIGN_BASE_URL", "SOVEREIGN_EMBED_MODEL",
            "SOVEREIGN_CHAT_MODEL", "GEMINI_API_KEY", "GEMINI_EMBED_MODEL", "GEMINI_CHAT_MODEL",
            "PROVIDER_MIN_INTERVAL", "PROVIDER_PRESSURE_WINDOW", "PREWARM"]

# A provider that has not answered by then counts as down: the question is answered
# from the file instead of leaving the reader waiting. Normal answers take 6-35 s.
LLM_TIMEOUT = 45.0

# The provider exception is for whoever fixes the deployment, never for a reader:
# DEBUG_ERRORS=1 in the environment turns it on, and it is off by default.
SHOW_ERRORS = os.environ.get("DEBUG_ERRORS", "").strip() in ("1", "true", "yes")


def _clean(value) -> str:
    """Secrets are pasted by hand: strip spaces, newlines and wrapping quotes."""
    if value is None:
        return ""
    return str(value).strip().strip('"').strip("'").strip()


def load_secrets() -> dict:
    """Copy Streamlit Secrets into os.environ, where providers.py looks.

    Streamlit exposes secrets through st.secrets, not the process environment, so
    without this bridge a key saved in Secrets is invisible to the app.
    """
    found = {}
    flat = {}
    try:
        secrets = st.secrets            # raises StreamlitSecretNotFoundError on .keys()
        for key in list(secrets.keys()):
            value = secrets[key]
            if isinstance(value, dict):  # [section] tables in secrets.toml
                for inner_key, inner in value.items():
                    flat[inner_key] = inner
            else:
                flat[key] = value
    except Exception:                    # no secrets configured: environment only
        flat = {}
    for key in ENV_KEYS:
        value = _clean(flat.get(key, ""))
        if value:
            os.environ[key] = value
            found[key] = "set"
    return found


SECRETS_SEEN = load_secrets()


def _index_fingerprint() -> str:
    """Identifies the index files on disk. It is passed to the cached loaders as an
    argument, so a rebuilt index lands on a new cache entry: Streamlit keeps a
    cache_resource alive across a script re-run, and without this a push that changes
    data/index/ kept answering from the old index in memory."""
    digest = hashlib.sha1()
    for rel in ("data/index/chunks_sovereigneg.jsonl", "data/index/chunks_gemini.jsonl",
                "data/index/meta_sovereigneg.json", "data/index/meta_gemini.json",
                "data/index/faiss_sovereigneg.bin", "data/index/faiss_gemini.bin",
                "data/index/chunks.npy", "data/index/sentences.npy",
                "clean/chunks.jsonl", "data/clean_kb.jsonl"):
        path = Path(rel)
        try:
            stat = path.stat()
            digest.update(f"{rel}:{stat.st_size}:{int(stat.st_mtime)}".encode())
        except OSError:
            digest.update(f"{rel}:missing".encode())
    return digest.hexdigest()[:12]


INDEX_FP = _index_fingerprint()


@st.cache_resource(show_spinner=False)
def get_rag(fingerprint: str = INDEX_FP) -> Rag:
    """The extractive answerer. Its precomputed vectors are tied to one corpus: if the
    corpus was rebuilt without them, BM25 alone still answers instead of the app
    failing on a stale .npy file. The reason is kept on the object, so the sidebar can
    say that the answer path is BM25 only instead of letting it happen silently."""
    try:
        return Rag(use_dense=False, use_static_vectors=True)
    except Exception as exc:                      # noqa: BLE001 - never crash the page
        print(f"[warn] static vectors unavailable ({exc}); extractive answers use BM25 only")
        rag = Rag(use_dense=False, use_static_vectors=False)
        rag.vector_error = f"{type(exc).__name__}: {exc}"
        return rag


@st.cache_resource(show_spinner=False)
def get_llm(fingerprint: str = INDEX_FP):
    """The LLM answerer, or None when no key or no index for that provider."""
    if not (os.environ.get("SOVEREIGN_API_KEY") or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("PROVIDER")):
        return None
    try:
        from src.rag_llm import RagLLM
        return RagLLM()
    except Exception as exc:                      # noqa: BLE001 - fall back, never crash
        st.session_state["llm_error"] = f"{type(exc).__name__}: {exc}"
        return None


AR = {
    "title": "مساعد MLOps MENA",
    "caption": "إجابات من قاعدة معرفة المجتمع، ومع كل إجابة القسم ورقم الصفحة من الملف.",
    "placeholder": "اكتب سؤالك عن المجتمع أو الكورسات أو الجلسات أو خرائط التعلّم...",
    "clear": "امسح الشات",
    "examples": "أسئلة بيجاوبها",
    "examples_note": "دي ستة أمثلة على اللي بجاوبه. تقدر تسأل بأي صياغة تانية.",
    "catalog": "كل الأسئلة اللي بيجاوبها",
    "catalog_note": "مقسمة حسب الموضوع. دوس على أي سؤال.",
    "sources": "المصادر",
    "passage": "المقطع الأصلي من الملف",
    "extractive": "إجابة استخراجية (بدون مفتاح)",
    "fallback": "الموديل مش متاح دلوقتي — دي أقرب ٣ مقاطع من الملف نفسه، من غير صياغة.",
    "model_down": "مش قادر أوصل للموديل دلوقتي. جرّب تاني بعد شوية، أو اسأل المجتمع مباشرة.",
    "closest": "المصادر",
    "fetching": "بجيب الإجابة من الملف...",
    "vectors_ok": "فيكتورز مطابقة للكوربس: {chunks} تشنك · {sentences} جملة · {model}",
    "bm25_why": "ليه؟",
}
EN = {
    "clear": "Clear chat",
    "examples": "Questions it answers",
    "examples_note": "Six of the questions it handles. Ask it in your own words.",
    "catalog": "Every question it answers",
    "catalog_note": "Grouped by topic. Click any question.",
    "sources": "Sources",
    "passage": "Source passage from the PDF",
    "fallback": "The model is unavailable right now - these are the 3 closest passages from the file itself, not a written answer.",
    "model_down": "I can't reach the model right now. Try again in a moment, or ask the community directly.",
    "closest": "Sources",
    "fetching": "Fetching the answer...",
}

EXAMPLES = [
    "مين مؤسسة المجتمع؟",
    "كورس MLOps Practitioner بكام؟",
    "إزاي أستلم شهادة الكورس؟",
    "الفلوس بترجع في كام يوم؟",
    "رودماب Basic MLOps Engineer بياخد قد إيه؟",
    "إيه الخدمات اللي بيقدمها للشركات؟",
]

# The full catalogue, grouped by topic, so a visitor does not have to invent a question.
# Every entry here was checked against the extractive path (the stricter of the two):
# if it answers there, the deployed dense path answers it too.
CATALOG_PATH = Path(__file__).resolve().parent / "data" / "question_catalog.json"
try:
    CATALOG = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
except Exception:                             # noqa: BLE001 - a missing catalogue must not break the app
    CATALOG = []

# Optional warm start (PREWARM=1, off by default so the Streamlit deployment is
# untouched): answer the sidebar examples once in a background thread, so the first
# visitor gets them from the answer cache instead of paying for a provider call.
# The thread only touches the answerer and the cache files, never Streamlit.
def _prewarm(llm) -> None:
    for question in EXAMPLES:
        try:
            llm.answer(question)
        except Exception:                     # noqa: BLE001 - a warm start must never raise
            pass


@st.cache_resource(show_spinner=False)
def _prewarm_once() -> bool:
    """Runs one thread per process, not one per session."""
    llm = get_llm(INDEX_FP)
    if llm is not None:
        threading.Thread(target=_prewarm, args=(llm,), daemon=True).start()
    return True

st.session_state.setdefault("messages", [])


def ask_llm(llm, prompt: str, history: list[str]) -> dict:
    """The LLM answer, or an exception - never an unbounded wait.

    The provider call has its own socket timeout, but a stalled provider can still
    hold the request for minutes, so the whole call runs in a worker thread with a
    bound; past it the caller answers from the file instead.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        # No answer cache on the live path: a cached answer can outlive the prompt that
        # produced it (a refund answer that had the previous question in front of it was
        # served again and again). The cache stays available for the offline eval, which
        # asks questions with no history.
        # A question asked with no context can use the answer cache; one asked inside a
        # conversation cannot, because the answer depends on what came before it.
        return pool.submit(llm.answer, prompt, history=history, use_cache=not history
                           ).result(timeout=LLM_TIMEOUT)
    except FutureTimeout as exc:
        raise TimeoutError(f"no answer within {LLM_TIMEOUT:.0f}s") from exc
    finally:
        pool.shutdown(wait=False)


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


def relevant_sources(sources: list[dict], answer: str, citations: list[str], limit: int = 2) -> list[dict]:
    """Only the passages the answer actually cited; word overlap is the fallback.

    The panel used to show the top retrieved passages, which is not what the answer
    used: on a certificate question it listed a Kubernetes section from page 9.
    """
    picked = []
    for cite in citations:
        m = re.search(r"(\d+)\s*$", cite)
        if not m:
            continue
        page = int(m.group(1))
        match = next((src for src in sources if src.get("page") == page), None)
        if match is not None and match not in picked:
            picked.append(match)
    if picked:
        return unique_sources(picked, limit)
    words = {w for w in re.findall(r"[\w\u0621-\u064a]{3,}", (answer or "").lower())}
    numbers = set(re.findall(r"\d[\d.,]*", answer or ""))
    scored = []
    for src in sources:
        text = (src.get("_text") or "").lower()
        hit = sum(1 for w in words if w in text) + 2 * sum(1 for n in numbers if n in text)
        if hit:
            scored.append((hit, src))
    scored.sort(key=lambda pair: -pair[0])
    picked = [src for _, src in scored][:limit]
    return unique_sources(picked or sources, limit)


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


AR_REFUSAL_LEAD = re.compile(r"^\s*(?:معرفش|لا أعرف|مش عارف)\s*[–—\-:،,]?\s*")
AR_REFUSAL_PARENS = re.compile(r"\s*[\(\[]\s*[\"'\u201c\u201d]?\s*(?:معرفش|لا أعرف|مش عارف)\s*[\"'\u201c\u201d]?\s*[\)\]]")
EN_REFUSAL_LEAD = re.compile(r"^\s*I\s*(?:don'?t|do not)\s*know\s*[–—\-:،,]?\s*", re.I)


def refusal_in_question_language(text: str, arabic: bool) -> str:
    """The refusal word follows the question's language, not the model's habit.

    A cached or model-written answer can open with "معرفش" on an English question,
    so the card reads half Arabic, half English. Display only: no prompt change.
    """
    text = (text or "").strip()
    if arabic:
        m = EN_REFUSAL_LEAD.match(text)
        if m and text[m.end():].strip():
            return "معرفش. " + text[m.end():].strip()
        return text
    # an English answer must not carry the Arabic refusal, wherever it sits:
    # the model writes I don't know ("معرفش") and a cached answer keeps that text
    text = AR_REFUSAL_PARENS.sub("", text).strip()
    m = AR_REFUSAL_LEAD.match(text)
    if m and text[m.end():].strip():
        rest = text[m.end():].strip()
        return "I don't know. " + rest[0].upper() + rest[1:]
    return text


def render_card(answer: str, state: str, arabic: bool, sources: list[dict],
                passage: str = "", mode: str = "") -> None:
    """Answer card: a coloured edge and label per state, then the sources."""
    style = STATE_STYLE.get(state, STATE_STYLE["answered"])
    label = style["ar"] if arabic else style["en"]
    answer = refusal_in_question_language(answer, arabic)
    prose, citations = split_citations(answer or "")
    citations = list(dict.fromkeys(citations))
    sources = relevant_sources(sources, answer, citations)
    # A refusal cites nothing: an out-of-scope card with passages under it reads as
    # "here is where I looked", which is noise on a question the file does not cover.
    if state == "out_of_scope":
        sources = []
    sources = [s for s in sources if (s.get("section") or "").strip() or str(s.get("page") or "").strip() not in ("", "-", "None")]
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
    # what this process actually loaded: a stale container is otherwise invisible,
    # and it can answer from an old index while the repo says something else
    _rag_info = get_rag(INDEX_FP)
    st.caption(f"index: {len(_rag_info.chunks)} chunks")
    # A degraded answer path must be visible, not silent: when the committed vectors
    # do not belong to the committed corpus the extractive path falls back to BM25
    # alone, and the reader deserves to know that before trusting an answer.
    _banner = vector_banner(_rag_info)
    if _banner["state"] == "bm25":
        st.markdown('<div dir="rtl" style="text-align:right;background:#fdecea;color:#8a1c12;'
                    'border:1px solid #f5c2c0;border-radius:8px;padding:0.5rem 0.6rem;'
                    'font-size:0.85rem;margin-bottom:0.5rem">'
                    + html.escape(_banner["badge"]) + "</div>", unsafe_allow_html=True)
        with st.expander(AR["bm25_why"]):
            st.code(_banner["detail"])
    else:
        try:
            _meta = json.loads((Path("data/index/meta.json")).read_text())
            st.caption(AR["vectors_ok"].format(chunks=_meta.get("chunks", "?"),
                                               sentences=_meta.get("sentences", "?"),
                                               model=_meta.get("model", "?")))
        except (OSError, ValueError):
            st.caption(_banner["badge"])
    st.markdown('<div dir="rtl" style="text-align:right;color:#4b5563;font-size:0.85rem;'
                'margin-bottom:0.8rem">' + AR["caption"] + "</div>", unsafe_allow_html=True)
    llm = get_llm(INDEX_FP)
    if os.environ.get("PREWARM", "").strip().lower() in ("1", "true", "yes"):
        _prewarm_once()
    if llm is not None:
        st.markdown(f'<div dir="ltr" style="font-size:0.78rem;color:#6b7280">'
                    f'{llm.provider.name} · {getattr(llm.provider, "chat_model", "")}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div dir="rtl" style="font-size:0.78rem;color:#6b7280;text-align:right">'
                    f'{AR["extractive"]}</div>', unsafe_allow_html=True)
        with st.expander("ليه الاستخراجي؟"):
            st.code("secrets seen: " + (", ".join(SECRETS_SEEN) or "none")
                    + "\nllm error: " + st.session_state.get("llm_error", "no key configured"))
            st.caption("المتغيرات المقروءة: SOVEREIGN_API_KEY أو GEMINI_API_KEY (وPROVIDER اختياري).")
    if st.button(AR["clear"], use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown(f"**{AR['examples']}**")
    st.caption(AR["examples_note"])
    for _i, _example in enumerate(EXAMPLES, 1):
        if st.button(f"{_i}. {_example}", use_container_width=True):
            st.session_state.pending = _example
            st.rerun()
    if CATALOG:
        st.markdown(f"**{AR['catalog']}**")
        st.caption(AR["catalog_note"])
        for _t, _topic in enumerate(CATALOG):
            with st.expander(_topic["topic"]):
                for _j, _q in enumerate(_topic["questions"]):
                    if st.button(_q, key=f"cat-{_t}-{_j}", use_container_width=True):
                        st.session_state.pending = _q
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

# The input must be drawn on every run: `pending or st.chat_input(...)` short-circuits,
# so clicking an example skipped the widget call and the box vanished from the page.
typed = st.chat_input(AR["placeholder"])
prompt = st.session_state.pop("pending", None) or typed
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = None
    fell_back = llm is None              # no key at all: the extractive answer is the answer
    # True only when the extractive answer is being used because the MODEL DECLINED the
    # question, not because the provider is down. A decline still deserves the file's
    # answer with its page; an outage gets the short "try again" line.
    use_extractive = False
    if llm is not None:
        try:
            # the previous turns (the current prompt is already the last entry), so a
            # short follow-up like "ومدته قد إيه؟" is rewritten into a standalone
            # question in src/rag_llm.py before retrieval
            # Only the last thing the user asked, and only so a follow-up that points
            # back at it can be rewritten. An assistant answer never enters the prompt:
            # that is how a previous topic leaked into the next question.
            # Only a short follow-up needs what came before it. A full question is
            # answered on its own, which also keeps it eligible for the answer cache:
            # context in the prompt is what made a cached answer wrong.
            history = ([m["content"] for m in st.session_state.messages[:-1]
                        if m.get("role") == "user"][-1:]
                       if len(prompt.split()) <= 4 else [])
            # a visible status while the provider works: the answer can take half a
            # minute, and an idle page looks broken
            asked_arabic = bool(re.search(r"[\u0600-\u06FF]", prompt))
            with st.spinner(AR["fetching"] if asked_arabic else EN["fetching"]):
                res = ask_llm(llm, prompt, history)
            if res.get("refused"):
                # The model said it does not know. The extractive path reads the same file
                # and cites the page it found, so ask it before the reader is told "I don't
                # know": every question the sidebar offers has to come back answered.
                probe = get_rag(INDEX_FP).answer(prompt, mode="extractive", answer_span="window")
                use_extractive = not probe.get("refused")
            if use_extractive:
                fell_back = True          # the block below builds the extractive answer
            else:
                payload = {"content": res["answer"] or "…", "state": res.get("state") or detect_state(res["answer"], res["refused"]),
                           "arabic": asked_arabic,
                           "sources": [{"section": h["chunk"]["section"], "page": h["chunk"]["page"],
                                        "_text": h["chunk"].get("text", "")} for h in res.get("hits", [])],
                           "passage": (res["hits"][0]["chunk"]["text"] if res.get("hits") else ""),
                           "mode": f'{res.get("provider", "")} · {res.get("chat_model", "")}'
                                   f'{" · cached" if res.get("cached") else ""}'}
        except Exception as exc:                  # noqa: BLE001 - fall back to extractive
            # provider down, out of quota, timed out: answer this question from the file
            fell_back = True
            st.session_state["llm_error"] = f"{type(exc).__name__}: {exc}"
            payload = None
    if payload is None:
        rag = get_rag(INDEX_FP)
        # A short follow-up ("ومدته قد إيه؟") carries no topic of its own: with the model
        # gone there is nothing to rewrite it, so the previous question goes into the
        # retrieval query. The answer still speaks in the language of what was just asked.
        retrieval_query = prompt
        if len(prompt.split()) <= 5:
            previous = next((m["content"] for m in reversed(st.session_state.messages[:-1])
                             if m.get("role") == "user"), "")
            if previous and previous.strip() != prompt.strip():
                retrieval_query = f"{previous} {prompt}"
        result = rag.answer(retrieval_query, mode="extractive", answer_span="window")
        passage = next((c["text"] for c in rag.chunks if c["chunk_id"] == result.get("chunk_id")), "")
        arabic = bool(re.search(r"[\u0600-\u06FF]", prompt))
        answer = pick_answer(result, passage)
        # Three passages, one per section, so a reader still sees where the answer
        # could have come from when the model is down. The first is the answer itself.
        extras, seen = [], {(result["section"], result["page"])}
        try:
            pool = rag.retrieve(analyze(prompt), k=10)
        except Exception:                      # noqa: BLE001 - the card above still stands
            pool = []
        for cand in pool:
            chunk = cand["chunk"]
            if (chunk["section"], chunk["page"]) in seen:
                continue
            seen.add((chunk["section"], chunk["page"]))
            extras.append({"section": chunk["section"], "page": chunk["page"],
                           "text": chunk["text"][:320]})
            if len(extras) == 2:
                break
        if llm is not None and not use_extractive:
            # Both providers are down. Never hand the reader raw file text as if it
            # were an answer: one short line in the question's language, and the
            # passages stay available behind the Sources expander.
            payload = {"content": AR["model_down"] if arabic else EN["model_down"],
                       "state": "model_down", "arabic": arabic,
                       "sources": [], "passage": "", "extras": extras, "mode": ""}
        else:
            payload = {"content": answer,
                       "state": detect_state(answer, bool(result.get("refused"))),
                       "arabic": arabic,
                       "sources": [{"section": result["section"], "page": result["page"]}],
                       "passage": passage,
                       "extras": extras,
                       "mode": f'extractive · page {result["page"] or "-"}'}
    # A founder question about another organisation is not this community's to answer:
    # the team table's founder row is the community's. The same words asked about a
    # company were answered with the community founder's name, and the pinned answer
    # was not the only path that did it - the extractive answer that replaces a model
    # decline read the same table. So the check sits on the question here, where every
    # path meets, and the reader gets the same one-line refusal a foreign question gets.
    from src.rag_llm import final_answer_gate
    _gated_text, _gated_state = final_answer_gate(prompt, payload["content"])
    if _gated_state:
        payload = {"content": _gated_text, "state": _gated_state,
                   "arabic": bool(re.search(r"[\u0600-\u06FF]", prompt)),
                   "sources": [], "passage": "", "mode": ""}
    with st.chat_message("assistant"):
        if fell_back and llm is None:
            st.warning(AR["fallback"] if payload["arabic"] else EN["fallback"])
        render_card(payload["content"], payload["state"], payload["arabic"],
                    payload["sources"], payload["passage"], payload["mode"])
        if payload.get("extras"):
            with st.expander(AR["closest"] if payload["arabic"] else EN["closest"]):
                if (fell_back and llm is not None and SHOW_ERRORS
                        and st.session_state.get("llm_error")):
                    # why the answer is not written: the exact exception, for whoever
                    # has to fix the provider or the key
                    st.caption(f"llm error: {st.session_state['llm_error']}")
                for extra in payload["extras"]:
                    st.markdown(f"**{extra['section']}** — page {extra['page']}")
                    st.caption(extra["text"].replace("\n", " "))
    st.session_state.messages.append({"role": "assistant", **payload})
