"""LLM and embedding providers, selected by environment variables.

Nothing secret lives in this repo. At runtime:

    SOVEREIGN_BASE_URL   default https://backend.sovereigneg.com/v1
    SOVEREIGN_API_KEY    the primary provider (chat + embeddings)
    SOVEREIGN_EMBED_MODEL  default SovereignEG/embeddinggemma-300m (768 dims)
    SOVEREIGN_CHAT_MODEL   default SovereignEG/Qwen3.8-27B-FP8
    GEMINI_API_KEY       fallback provider (chat + embeddings)
    GEMINI_EMBED_MODEL   default gemini-embedding-001
    GEMINI_CHAT_MODEL    default gemini-flash-latest

`get_provider()` uses PROVIDER when set (sovereigneg | gemini) and otherwise
picks whichever key is configured, SovereignEG first. Each provider keeps its
own index file: the embedding models have different dimensions, so an index
built by one is never queried by the other.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request


class ProviderError(RuntimeError):
    pass


class RateLimited(ProviderError):
    """429 from the provider after every retry: the caller may switch provider."""


class ProviderTimeout(ProviderError):
    """The provider did not answer inside its deadline: treat it as down."""


# The Student plan allows 20 requests per minute across the organisation, so the
# client paces itself instead of collecting 429s. Override with
# PROVIDER_MIN_INTERVAL (seconds) if the plan changes.
# 1.5 s = 40 requests/minute: the key's dashboard shows a 1,000/min limit, and a
# question costs 2-3 requests, so the old 4 s was adding ~10 s of pure waiting.
_PACE = float(os.environ.get("PROVIDER_MIN_INTERVAL", "1.5"))
# Pacing is a reaction to pressure, not a tax on every call: the wait only applies
# for a minute after the provider actually returned 429. A quiet provider is asked
# as fast as it answers, which is what a live demo needs; a busy one is slowed
# down until it stops complaining.
_PRESSURE_WINDOW = float(os.environ.get("PROVIDER_PRESSURE_WINDOW", "60"))
_pace_lock = threading.Lock()
_last_call = [0.0]
_last_429 = [0.0]


def _note_pressure() -> None:
    _last_429[0] = time.monotonic()


def _pace_wait() -> None:
    if _PACE <= 0:
        return
    with _pace_lock:
        if time.monotonic() - _last_429[0] > _PRESSURE_WINDOW:
            return
        now = time.monotonic()
        wait = _PACE - (now - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()


def _post(url: str, payload: dict, headers: dict, timeout: int = 180, retries: int = 3) -> dict:
    body = json.dumps(payload).encode("utf-8")
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers={**headers,
                                                             "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            last = ProviderError(f"{exc.code} from {url}: {detail}")
            if exc.code == 429:
                _note_pressure()
                # short backoff first: a demo answer is worth waiting seconds for,
                # not minutes. After the last attempt the caller can fall back.
                if attempt + 1 >= retries:
                    raise RateLimited(f"429 from {url}: {detail}")
                time.sleep(3 * (attempt + 1))
                continue
            if exc.code in (500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue
            raise last
        except (urllib.error.URLError, TimeoutError) as exc:
            last = ProviderError(f"network error for {url}: {exc}")
            time.sleep(2 * (attempt + 1))
    raise last or ProviderError("unknown provider failure")


class Provider:
    name = "base"
    embed_model = ""
    dim = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def chat(self, messages: list[dict], max_tokens: int = 700, temperature: float = 0.0) -> str:
        raise NotImplementedError


class SovereignProvider(Provider):
    name = "sovereigneg"

    def __init__(self) -> None:
        self.base = os.environ.get("SOVEREIGN_BASE_URL", "https://backend.sovereigneg.com/v1").rstrip("/")
        self.key = os.environ.get("SOVEREIGN_API_KEY", "").strip()
        self.embed_model = os.environ.get("SOVEREIGN_EMBED_MODEL", "SovereignEG/embeddinggemma-300m")
        self.chat_model = os.environ.get("SOVEREIGN_CHAT_MODEL", "SovereignEG/Qwen3.8-27B-FP8")
        if not self.key:
            raise ProviderError("SOVEREIGN_API_KEY is not set")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"}

    def embed(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            _pace_wait()
            data = _post(f"{self.base}/embeddings",
                         {"model": self.embed_model, "input": chunk}, self._headers())
            rows = sorted(data["data"], key=lambda r: r.get("index", 0))
            out.extend(r["embedding"] for r in rows)
        return out

    def chat(self, messages: list[dict], max_tokens: int = 700, temperature: float = 0.0) -> str:
        return self.chat_detailed(messages, max_tokens, temperature)["text"]

    def chat_detailed(self, messages: list[dict], max_tokens: int = 700,
                      temperature: float = 0.0) -> dict:
        _pace_wait()
        payload = {"model": self.chat_model, "messages": messages,
                   "max_tokens": max_tokens, "temperature": temperature}
        # The default chat model is a reasoning model: left on, it spends ~1,300
        # reasoning characters before writing, which is most of a 10-20 s answer.
        # "none" keeps the same model and the same prompt; set
        # SOVEREIGN_REASONING_EFFORT (low/medium/high) or empty to turn thinking back on.
        effort = os.environ.get("SOVEREIGN_REASONING_EFFORT", "none").strip()
        if effort:
            payload["reasoning_effort"] = effort
        data = _post(f"{self.base}/chat/completions", payload, self._headers())
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {"text": (message.get("content") or "").strip(),
                "finish_reason": choice.get("finish_reason"),
                "reasoning_chars": len(message.get("reasoning_content") or ""),
                "model": data.get("model", self.chat_model)}


class GeminiProvider(Provider):
    name = "gemini"
    base = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self) -> None:
        self.key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.embed_model = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.chat_model = os.environ.get("GEMINI_CHAT_MODEL", "gemini-flash-lite-latest")
        if not self.key:
            raise ProviderError("GEMINI_API_KEY is not set")

    def _headers(self) -> dict:
        return {"x-goog-api-key": self.key}

    def embed(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            requests = [{"model": f"models/{self.embed_model}", "content": {"parts": [{"text": t}]}}
                        for t in texts[i:i + batch]]
            data = _post(f"{self.base}/models/{self.embed_model}:batchEmbedContents",
                         {"requests": requests}, self._headers())
            out.extend(e["values"] for e in data["embeddings"])
        return out

    def chat(self, messages: list[dict], max_tokens: int = 700, temperature: float = 0.0) -> str:
        return self.chat_detailed(messages, max_tokens, temperature)["text"]

    def chat_detailed(self, messages: list[dict], max_tokens: int = 700,
                      temperature: float = 0.0) -> dict:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": "user" if m["role"] == "user" else "model",
                  "parts": [{"text": m["content"]}]}
                 for m in messages if m["role"] != "system"]
        payload: dict = {"contents": turns,
                         "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        data = _post(f"{self.base}/models/{self.chat_model}:generateContent", payload, self._headers())
        candidates = data.get("candidates") or [{}]
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return {"text": "".join(p.get("text", "") for p in parts).strip(),
                "finish_reason": candidates[0].get("finishReason"),
                "reasoning_chars": 0, "model": self.chat_model}


def get_provider() -> Provider:
    """PROVIDER wins when set; otherwise SovereignEG, then Gemini."""
    wanted = os.environ.get("PROVIDER", "").strip().lower()
    if wanted in ("sovereigneg", "sovereign", "sovereign_eg"):
        return SovereignProvider()
    if wanted == "gemini":
        return GeminiProvider()
    if os.environ.get("SOVEREIGN_API_KEY", "").strip():
        return SovereignProvider()
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return GeminiProvider()
    raise ProviderError(
        "No provider configured. Set SOVEREIGN_API_KEY (primary) or GEMINI_API_KEY (fallback) "
        "in the environment or in Streamlit secrets. The no-LLM branch needs neither.")


def provider_status() -> dict:
    """What the UI shows instead of a guess about which provider is live."""
    if os.environ.get("SOVEREIGN_API_KEY", "").strip():
        p = SovereignProvider()
        return {"name": p.name, "chat_model": p.chat_model, "embed_model": p.embed_model}
    if os.environ.get("GEMINI_API_KEY", "").strip():
        p = GeminiProvider()
        return {"name": p.name, "chat_model": p.chat_model, "embed_model": p.embed_model}
    return {"name": "none", "chat_model": "", "embed_model": ""}
