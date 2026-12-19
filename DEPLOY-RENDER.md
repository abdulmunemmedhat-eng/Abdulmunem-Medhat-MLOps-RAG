# Deploy on Render (Frankfurt, free)

Why: Streamlit Community Cloud sleeps after 12 hours and needs a click to wake, and its
host is far from the provider (a fresh answer measured 20-45 s there). A free Render web
service in Frankfurt wakes itself on the first request and sits next to the provider.

## Steps

1. Render account: **Sign in with GitHub** as `abdulmunemmedhat-eng` (no new password).
2. New → Blueprint → pick the repo `Abdulmunem-Medhat-MLOps-RAG`, branch `main`.
   Render reads `render.yaml` from the repo root.
3. It asks for the value of `SOVEREIGN_API_KEY` (the entry marked `sync: false`).
   Paste the same key the Streamlit app uses. `PROVIDER=sovereigneg` and `PREWARM=1`
   are already in the blueprint.
4. Apply. The first build installs `streamlit`, `numpy` and `faiss-cpu` (a few minutes).
5. Open the `onrender.com` URL in a private window. It must answer without any click.

## Keeping it awake until after 31 December

A free Render service spins down after 15 minutes without inbound traffic and takes about
a minute to come back (no click, just a wait). A scheduled GitHub Action in the same repo
removes that wait: it is free for public repositories and does not call the model.

`.github/workflows/keep-warm.yml`:

```yaml
name: keep-warm
on:
  schedule:
    - cron: "*/10 * * * *"
  workflow_dispatch:
jobs:
  ping:
    runs-on: ubuntu-latest
    steps:
      - name: ping the demo
        run: curl -fsS --max-time 90 "https://<the-render-url>" > /dev/null || true
```

Notes:
- GitHub's scheduler can be late by a few minutes under load; 10 minutes leaves room under
  Render's 15.
- Scheduled workflows are disabled after 60 days without repository activity; a commit
  before mid-January keeps it alive.
- The ping only loads the page. It does not send a question, so it costs no provider quota.

## What stays on Streamlit

The Streamlit deployment keeps running as the backup link. Its answer cache is per
container and is wiped on every restart; `PREWARM=1` is deliberately **not** set there, so
nothing changes for it.
