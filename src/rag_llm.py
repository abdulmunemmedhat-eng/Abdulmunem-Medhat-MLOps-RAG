"""Hybrid retrieval (dense API embeddings + BM25F, fused with RRF) and an LLM answer.

The dense side is an API call at query time: no model is loaded locally, so the
free CPU host can serve it. BM25F is the same field-weighted scorer the no-LLM
branch uses (section x2, bilingual label x1, body x1, b=0.25).

Answer rules, enforced in the system prompt and checked in evaluation:
  * answer only from the retrieved passages, cite [section - page N];
  * answer in the language of the question (Arabic / Egyptian Arabic / English);
  * if the file marks something as unpublished, say it is not published;
  * if the passages do not answer it, print the OUT_OF_SCOPE marker and point at
    the community channels that the file itself lists.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np

from .providers import Provider, ProviderError, RateLimited, get_provider
from .rag import BM25, tokenize

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data" / "index"
CACHE_DIR = ROOT / "data" / "cache" / "answers"
LOG_DIR = ROOT / "data" / "logs"
OUT_OF_SCOPE = "[OUT_OF_SCOPE]"

SYSTEM = """You are the MLOps MENA community assistant. You answer from the passages given to you and nothing else.

Rules:
1. Use ONLY the passages. Never add a fact, number, price, date, name or link that is not in them.
2. Two different cases, never mixed:
   a. The file knows the topic but marks it unpublished, not announced or a TODO (founding year, co-founder, FDE and LLMOps program dates, consultation prices, company service prices). Say the information is not published in the data yet — "المعلومة دي غير منشورة في البيانات" — and still give the section and page where the file says so.
   b. The question is outside the knowledge base entirely (weather, other platforms' prices, football, chit-chat). Output {marker} on its own line, say you do not know ("معرفش"), point to the community channels below (WhatsApp, Discord, Telegram, hello@mlopsmena.com; for booking or courses academy.mlopsmena.com/en/contact), and cite the section and page where those channels are listed.
3. Cite every answer with [<section> — page <N>] using the section name and page printed on the passage you used. An answer with no citation is wrong, including the "not published" answer.
4. Answer in the language the question was asked in: Modern Standard Arabic, Egyptian Arabic, or English. Never answer an Arabic question in English.
5. Be brief: two to four sentences, then the citations. No preamble.

Community channels from the file:
{channels}
"""


def community_channels(chunks: list[dict]) -> list[str]:
    """Channel links the knowledge base itself lists, with where they came from."""
    found: dict[str, str] = {}
    patterns = [
        r"https?://(?:www\.)?discord\.(?:gg|com)/[A-Za-z0-9/_\-]+",
        r"https?://(?:chat\.)?whatsapp\.com/[A-Za-z0-9/_\-?=]+",
        r"https?://(?:www\.)?wa\.me/[0-9]+",
        r"https?://t\.me/[A-Za-z0-9_]+",
        r"https?://(?:www\.)?linkedin\.com/[A-Za-z0-9/_\-]+",
        r"[A-Za-z0-9._%+\-]+@mlopsmena\.com",
    ]
    for chunk in chunks:
        for pat in patterns:
            for hit in re.findall(pat, chunk["text"]):
                found.setdefault(hit.rstrip(".,);"), f"{chunk['section']} — page {chunk['page']}")
    names = []
    low = " ".join(c["text"].lower() for c in chunks)
    for label, needle in [("Discord", "discord"), ("WhatsApp", "whatsapp"),
                          ("Telegram", "telegram"), ("YouTube", "youtube"),
                          ("LinkedIn", "linkedin")]:
        if needle in low:
            names.append(label)
    lines = [f"- {label}: {', '.join(n for n in names)}" for label in names[:1]]
    lines = [f"- community platforms mentioned in the file: {', '.join(names)}"] if names else []
    lines += [f"- {url} (source: {src})" for url, src in found.items()]
    return lines


class RagLLM:
    def __init__(self, provider: Provider | None = None, index_dir: Path = INDEX_DIR) -> None:
        self.provider = provider or get_provider()
        self.index_dir = index_dir
        self.stem = self.provider.name
        meta_path = index_dir / f"meta_{self.stem}.json"
        if not meta_path.exists():
            raise RuntimeError(f"no index for provider '{self.stem}': build it with "
                               f"PROVIDER={self.stem} python3 scripts/build_index.py")
        meta = json.loads(meta_path.read_text())
        if meta["embed_model"] != self.provider.embed_model:
            raise RuntimeError(
                f"index was built with {meta['embed_model']} but the provider is "
                f"{self.provider.embed_model}: rebuild with scripts/build_index.py")
        self.meta = meta
        self.chunks = [json.loads(l) for l in
                       (index_dir / f"chunks_{self.stem}.jsonl").read_text().splitlines() if l.strip()]
        self.index = faiss.read_index(str(index_dir / f"faiss_{self.stem}.bin"))
        self.docs = [tokenize(c["section"]) * 2 + tokenize(c.get("section_label", "")) + tokenize(c["text"])
                     for c in self.chunks]
        self.bm25 = BM25(self.docs, b=0.25)
        self.channels = community_channels(self.chunks)
        self.cache_dir = CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = LOG_DIR / "llm_calls.jsonl"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self._fallback: "RagLLM | None" = None
        self._fallback_tried = False

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, k: int = 5, pool: int = 20) -> list[dict]:
        vector = np.array(self.provider.embed([question]), dtype="float32")
        faiss.normalize_L2(vector)
        _, ids = self.index.search(vector, min(pool, len(self.chunks)))
        dense = [int(i) for i in ids[0] if i >= 0]
        scores = self.bm25.scores(tokenize(question))
        sparse = sorted(range(len(scores)), key=lambda i: -scores[i])[:pool]
        fused: dict[int, float] = defaultdict(float)
        for rank, idx in enumerate(dense):
            fused[idx] += 1.0 / (60 + rank + 1)
        for rank, idx in enumerate(sparse):
            if scores[idx] <= 0:
                continue
            fused[idx] += 1.0 / (60 + rank + 1)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [{"chunk": self.chunks[i], "score": round(s, 5),
                 "dense_rank": (dense.index(i) + 1) if i in dense else None,
                 "bm25_rank": (sparse.index(i) + 1) if i in sparse else None}
                for i, s in top]

    # ------------------------------------------------------------------- cache/logs
    def _cache_key(self, question: str, k: int) -> str:
        raw = "|".join([self.provider.name, getattr(self.provider, "chat_model", ""),
                        self.meta.get("embed_model", ""), self.meta.get("corpus_hash", ""),
                        str(k), question.strip().lower()])
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                return None
        return None

    def _cache_put(self, key: str, payload: dict) -> None:
        (self.cache_dir / f"{key}.json").write_text(json.dumps(payload, ensure_ascii=False))

    def _log(self, record: dict) -> None:
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _other_provider(self) -> "RagLLM | None":
        """The other provider, if its key is configured and its index exists."""
        if self._fallback_tried:
            return self._fallback
        self._fallback_tried = True
        names = {"sovereigneg": "gemini", "gemini": "sovereigneg"}
        other = names.get(self.provider.name)
        if not other:
            return None
        key_env = "GEMINI_API_KEY" if other == "gemini" else "SOVEREIGN_API_KEY"
        if not os.environ.get(key_env, "").strip():
            return None
        if not (self.index_dir / f"meta_{other}.json").exists():
            return None
        saved = os.environ.get("PROVIDER")
        os.environ["PROVIDER"] = other
        try:
            self._fallback = RagLLM(index_dir=self.index_dir)
        except Exception as exc:                      # noqa: BLE001 - report, never crash
            print(f"[warn] fallback provider {other} unavailable: {exc}")
            self._fallback = None
        finally:
            if saved is None:
                os.environ.pop("PROVIDER", None)
            else:
                os.environ["PROVIDER"] = saved
        return self._fallback

    # ------------------------------------------------------------------- answering
    def answer(self, question: str, k: int = 5, max_tokens: int = 700, use_cache: bool = True) -> dict:
        hits = self.retrieve(question, k=k)
        passages = []
        for n, hit in enumerate(hits, start=1):
            c = hit["chunk"]
            passages.append(f"[{n}] section: {c['section']} | page: {c['page']}\n{c['text']}")
        system = SYSTEM.format(marker=OUT_OF_SCOPE, channels="\n".join(self.channels) or "- none listed")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": "Passages:\n" + "\n\n".join(passages)
                                                + f"\n\nQuestion: {question}"}]
        key = self._cache_key(question, k)
        if use_cache:
            cached = self._cache_get(key)
            if cached:
                cached["cached"] = True
                return cached

        detail = self._call_with_fallback(messages, max_tokens)
        text = detail["text"]
        if not text.strip():
            # a reasoning model can spend the whole budget before writing anything
            detail = self._call_with_fallback(messages, max_tokens * 3)
            text = detail["text"]
        if not text.strip():
            # still nothing: show the best retrieved passage, never an empty bubble
            top = hits[0]["chunk"]
            text = (top["text"].split("\n")[0][:400]
                    + f"\n\n[{top['section']} — page {top['page']}]")
            detail = {**detail, "fallback": "extractive"}
        refused = OUT_OF_SCOPE in text
        clean = text.replace(OUT_OF_SCOPE, "").strip()
        pages = [int(p) for p in re.findall(r"(?:صفحة|page)\s*(\d+)", clean, re.I)]
        result = {"answer": clean, "refused": refused, "cited_pages": pages,
                  "sources": [{"section": h["chunk"]["section"], "page": h["chunk"]["page"],
                               "score": h["score"], "kind": h["chunk"]["kind"]} for h in hits],
                  "hits": hits, "provider": detail.get("provider", self.provider.name),
                  "chat_model": detail.get("model", getattr(self.provider, "chat_model", "")),
                  "finish_reason": detail.get("finish_reason"),
                  "fallback": detail.get("fallback"), "cached": False}
        self._log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "q": question,
                   "provider": result["provider"], "finish_reason": result["finish_reason"],
                   "reasoning_chars": detail.get("reasoning_chars", 0),
                   "empty": not text.strip(), "fallback": result["fallback"],
                   "cited_pages": pages, "refused": refused})
        if use_cache:
            self._cache_put(key, result)
        return result

    def _call_with_fallback(self, messages: list[dict], max_tokens: int) -> dict:
        """Chat once; on 429 or a provider failure try the other provider."""
        try:
            detail = self.provider.chat_detailed(messages, max_tokens=max_tokens)
            detail["provider"] = self.provider.name
            return detail
        except (RateLimited, ProviderError) as exc:
            other = self._other_provider()
            if other is None:
                raise
            print(f"[warn] {self.provider.name} failed ({exc}); using {other.provider.name}")
            detail = other.provider.chat_detailed(messages, max_tokens=max_tokens)
            detail["provider"] = other.provider.name
            return detail


if __name__ == "__main__":
    rag = RagLLM()
    for q in ["كورس MLOps Practitioner بكام؟", "مين مؤسس المجتمع؟", "إيه أسعار السيرفرات في 2027؟"]:
        res = rag.answer(q)
        print("Q:", q)
        print("  refused:", res["refused"], "| pages:", res["cited_pages"])
        print("  A:", res["answer"][:300].replace("\n", " "))
        print("  top source:", res["sources"][0])
