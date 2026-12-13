# Deploy on Streamlit Community Cloud (for me, not for the user)

Prerequisites, all already in the repo: `app.py`, `requirements.txt`, `clean/chunks.jsonl`,
`data/index/{chunks,sentences}.npy`. No secret is needed - the app runs extractive with the
precomputed vectors.

1. Open https://share.streamlit.io and sign in with GitHub (the `abdulmunemmedhat-eng` account).
2. "Create app" -> "Deploy a public app from GitHub".
3. Repository: `abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG`
   Branch: `main`
   Main file path: `app.py`
4. Optional: set the app URL subdomain, e.g. `mlops-mena-rag`.
5. "Deploy". First build takes a couple of minutes (it installs streamlit + numpy only).
6. Do **not** add any secret under "Advanced settings": the app needs none, and the
   SovereignEG key must never be stored in a public app's secrets.
7. After it is live, open the URL in a private window (no GitHub login) to confirm the
   graders can reach it, and keep the URL for the submission form.

If a rebuild is needed after a push: the app redeploys automatically from `main`.

Troubleshooting:
- `ModuleNotFoundError: src` -> the main file path must be `app.py` at the repo root.
- `vector files do not match the corpus` -> `clean/chunks.jsonl` changed without rebuilding
  the vectors: run `python tools_build_vectors.py` locally and push `data/index/`.
- Slow first load -> check the build log; only `streamlit` and `numpy` should install.
