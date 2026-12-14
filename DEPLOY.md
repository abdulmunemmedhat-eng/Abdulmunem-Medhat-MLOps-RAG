# Deploy on Streamlit Community Cloud

The app runs in two modes, and the difference is only whether a provider key is present:

| mode | what it needs | what the user sees |
|---|---|---|
| **extractive** (default, no key) | nothing secret; `data/index/` committed | the best passage quoted with its section and page |
| **LLM** | `SOVEREIGN_API_KEY` (or `GEMINI_API_KEY`) in **Secrets** | a written answer in the question's language, with code-mapped citations |

Both modes use the same corpus and chunks. The sidebar names the mode: `sovereigneg · SovereignEG/Qwen3.8-27B-FP8`, or `إجابة استخراجية (بدون مفتاح)`.

## Steps

1. Open https://share.streamlit.io and sign in with GitHub (`abdulmunemmedhat-eng`).
2. "Create app" → "Deploy a public app from GitHub".
3. Repository `abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG`, branch `main`, main file path `app.py`.
4. Optional: pick the subdomain, e.g. `mlops-mena-rag`.
5. "Deploy". The first build installs `streamlit`, `numpy` and `faiss-cpu` (a couple of minutes).
6. For the LLM mode, open **Advanced settings → Secrets** and add one line:

   ```toml
   SOVEREIGN_API_KEY = "..."
   ```

   The app copies Secrets into the environment at start-up (`load_secrets()` in `app.py`), strips
   quotes and whitespace, and reads the same names the README lists: `SOVEREIGN_API_KEY`,
   `SOVEREIGN_BASE_URL`, `SOVEREIGN_EMBED_MODEL`, `SOVEREIGN_CHAT_MODEL`, `GEMINI_API_KEY`,
   `GEMINI_EMBED_MODEL`, `GEMINI_CHAT_MODEL`, `PROVIDER`, `PROVIDER_MIN_INTERVAL`.

   SovereignEG is the default provider: leave `PROVIDER` unset and it is used whenever its key
   exists. Gemini is the documented fallback (per-model daily limits on its free tier), used
   only when its key is present and SovereignEG fails.
   A key pasted with quotes or a trailing newline is handled.
7. Leave Secrets empty to stay in extractive mode. If a key is set but the provider call fails,
   the sidebar's **«ليه الاستخراجي؟»** expander shows which secret names were seen and the exact
   exception, and the app still answers extractively instead of showing a blank page.
8. After it is live, open the URL in a private window (no GitHub login) to confirm a grader can
   reach it, and keep the URL for the submission form.

Rebuilds happen automatically on every push to `main`.

## Troubleshooting

- `ModuleNotFoundError: src` → main file path must be `app.py` at the repo root.
- `ModuleNotFoundError: faiss` → `requirements.txt` must include `faiss-cpu`.
- `no index for provider 'gemini'` → build it: `PROVIDER=gemini python3 scripts/build_index.py`.
- `vector files do not match the corpus` → `clean/chunks.jsonl` changed without rebuilding:
  run `python3 tools_build_vectors.py` and push `data/index/`.
- 429 from the provider → the Student plan allows 20 requests/minute; the client paces itself
  (`PROVIDER_MIN_INTERVAL`) and falls back to the other provider when its key is present.
