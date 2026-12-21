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
   `GEMINI_EMBED_MODEL`, `GEMINI_CHAT_MODEL`, `PROVIDER`, `PROVIDER_MIN_INTERVAL`, `PROVIDER_PRESSURE_WINDOW`, `PREWARM`.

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

## Keep the app awake

Streamlit Community Cloud sleeps an app after a few idle hours, and a grader who lands on the sleep
screen sees nothing. A plain `curl` does **not** detect this: Streamlit returns the same small HTML
shell with HTTP 200 whether the app is awake or asleep, and the sleep screen is drawn by JavaScript.
A check that greps the `curl` body is a false green.

The workflow below opens the URL in a real headless browser, waits for the page to settle, clicks
**"get this app back up"** if it is offered, and fails the run if the sleep screen is still there.
It runs every 6 hours.

Add it at `.github/workflows/keep-warm.yml` through the GitHub web UI (or a token with the
`workflow` scope; a `repo`-only token is refused by GitHub for files under `.github/workflows/`).
After the first scheduled run, check the **Actions** tab: the run itself is the proof, not a manual
`curl`.

**That file is not in this repository, and it never was.** The YAML below is what to create in the
GitHub web UI; it is not a copy of a file you will find in the tree, and nothing in this branch
tries to add it. Checked on 2026-12-20, from the clone and from GitHub's API:

- `git log --all -- .github` prints nothing, and so does
  `git log --all --diff-filter=A -- '.github/**'`: no commit has ever added a path under
  `.github/`, across all commits on all refs (run `git rev-list --all --count` yourself; the number
  moves with every commit, so it is not written here).
- `GET /repos/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/contents/.github` answers **404**.
- The recursive tree of `main` (`/git/trees/main?recursive=1`) lists **110 entries** with
  `truncated: false`, and none of them starts with `.github`.
- `GET /repos/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/actions/workflows` answers
  `total_count: 0`: GitHub knows no workflow for this repository, which is what the empty
  **Actions** tab shows.

So "the keep-warm workflow runs every 6 hours" is not a property of this repository, and an
Actions badge for it would point at a workflow that does not exist. Adding the file is a separate
change, made by hand with a token that carries the `workflow` scope; the token used for this
branch is `repo`-scoped, and GitHub refuses a push that creates anything under
`.github/workflows/` without that scope.

```yaml
name: keep-warm

on:
  schedule:
    - cron: "0 */6 * * *"
  workflow_dispatch:

permissions:
  contents: read

jobs:
  ping:
    runs-on: ubuntu-latest
    timeout-minutes: 6
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install Playwright Chromium
        run: |
          pip install playwright
          playwright install chromium --with-deps
      - name: Open app in a real browser and wake it if sleeping
        run: |
          python - <<'PY'
          import sys
          from playwright.sync_api import sync_playwright

          URL = "https://abdulmunem-medhat-mlops-rag-h5inzipxgtj6meilnuvyz4.streamlit.app/"

          with sync_playwright() as p:
              browser = p.chromium.launch(headless=True)
              page = browser.new_page()
              page.goto(URL, wait_until="domcontentloaded", timeout=60000)
              page.wait_for_timeout(10000)

              for frame in page.frames:
                  btn = frame.locator("button", has_text="get this app back up")
                  if btn.count() > 0:
                      print("app asleep, clicking wake button")
                      btn.first.click()
                      page.wait_for_timeout(45000)
                      break

              text = " ".join(
                  f.inner_text("body") for f in page.frames if f.locator("body").count() > 0
              ).lower()
              browser.close()

          if "gone to sleep" in text:
              print("FAIL: app is still on the sleep screen")
              sys.exit(1)
          print("OK: app is awake")
          PY
```

If the app must be guaranteed awake at a specific hour (a demo slot), open it once in a browser
about 15 minutes before, or add a second `cron` entry for that hour: waking is what resets the idle
timer, and a browser visit is the only thing that does it reliably.
