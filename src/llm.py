"""Optional LLM layer.

The pipeline runs with no key at all (extractive answers).  When a key is
present it is used to write the answer from the retrieved passages only.

Providers, first match wins:
  SOVEREIGNEG_API_KEY          -> SovereignEG (MENA inference API, OpenAI-compatible)
  GROQ_API_KEY                 -> Groq, OpenAI-compatible endpoint
  GEMINI_API_KEY               -> Google AI Studio (Gemini)
  LLM_BASE_URL + LLM_API_KEY   -> any OpenAI-compatible endpoint
                                  (Ollama, vLLM, OpenRouter, ...)

LLM_BASE_URL may be either the API base ("https://host/v1") or the full
chat-completions URL; /chat/completions is appended when it is missing.

Nothing here runs unless one of those variables is set.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

SOVEREIGNEG_BASE = "https://backend.sovereigneg.com/v1"
# chat model the SovereignEG docs use in every integration example; override with
# SOVEREIGNEG_MODEL, and list live ids with GET {base}/models
DEFAULT_SOVEREIGNEG_MODEL = "SovereignEG/Qwen3.8-27B-FP8"

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_TIMEOUT = 45

# last call metadata, for reporting what actually answered
LAST_USAGE: dict = {}


def _endpoint(url: str) -> str:
    """Accept a base URL or a full endpoint; return the chat-completions URL."""
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return url + "/chat/completions"


def config() -> dict | None:
    key = os.getenv("SOVEREIGNEG_API_KEY")
    if key:
        return {"provider": "sovereigneg",
                "url": _endpoint(os.getenv("SOVEREIGNEG_BASE_URL", SOVEREIGNEG_BASE)),
                "model": os.getenv("SOVEREIGNEG_MODEL", DEFAULT_SOVEREIGNEG_MODEL),
                "key": key, "style": "openai"}
    key = os.getenv("GROQ_API_KEY")
    if key:
        return {"provider": "groq",
                "url": os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1/chat/completions"),
                "model": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
                "key": key, "style": "openai"}
    key = os.getenv("GEMINI_API_KEY")
    if key:
        model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        return {"provider": "gemini",
                "url": os.getenv("GEMINI_BASE_URL",
                                 "https://generativelanguage.googleapis.com/v1beta/models/"
                                 f"{model}:generateContent"),
                "model": model, "key": key, "style": "gemini"}
    base = os.getenv("LLM_BASE_URL")
    if base:
        return {"provider": "openai-compatible", "url": _endpoint(base),
                "model": os.getenv("LLM_MODEL", "local"),
                "key": os.getenv("LLM_API_KEY", ""), "style": "openai"}
    return None


def available() -> str | None:
    cfg = config()
    return cfg["provider"] if cfg else None


def complete(system: str, user: str, max_tokens: int = 500,
             timeout: int = DEFAULT_TIMEOUT) -> str:
    """One chat completion. Raises RuntimeError with a readable message on failure."""
    cfg = config()
    if not cfg:
        raise RuntimeError("no LLM configured")
    if cfg["style"] == "openai":
        body = {"model": cfg["model"], "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        headers = {"Content-Type": "application/json"}
        if cfg["key"]:
            headers["Authorization"] = f"Bearer {cfg['key']}"
    else:
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens}}
        headers = {"Content-Type": "application/json", "x-goog-api-key": cfg["key"]}
    req = urllib.request.Request(cfg["url"], data=json.dumps(body).encode(),
                                 headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise RuntimeError(f"{cfg['provider']} HTTP {exc.code}: {detail}") from exc
    except Exception as exc:  # network, DNS, timeout
        raise RuntimeError(f"{cfg['provider']} request failed: {exc}") from exc
    LAST_USAGE.clear()
    LAST_USAGE.update({"provider": cfg["provider"], "model": payload.get("model", cfg["model"]),
                       "usage": payload.get("usage", {})})
    if cfg["style"] == "openai":
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"unexpected {cfg['provider']} response: {str(payload)[:200]}") from exc
    try:
        return payload["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"unexpected gemini response: {str(payload)[:200]}") from exc
