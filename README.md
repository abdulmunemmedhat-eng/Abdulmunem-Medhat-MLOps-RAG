# MLOps MENA RAG Assistant — no-LLM branch (bonus)

The same source document as `main`. This branch ships **48 chunks** (`clean/chunks.jsonl`) and `main` is on **61** (re-chunked in `de9e0fb`), so the two branches are not on the same chunk count: every number below was measured on this branch's 48 chunks at `5526544` (2026-12-14), the commit that recorded these reports, and is not a chunk-for-chunk comparison with `main`. The retrieval stack differs too (lexical BM25F + char n-gram + static sentence vectors, where `main` runs FAISS dense + BM25F) and **no language model**: the answer is the best
sentence from the best passage, quoted with its section and page. No API key, no model
download, no cost. This branch is the comparison baseline for the LLM version.

## What runs here

```
data/raw/*.pdf
   │  scripts/clean_kb.py        (identical to main: extractor comparison, Arabic OCR,
   │                              furniture, dates, duplicates, FAQ re-pairing)
   ▼
data/clean_kb.jsonl               252 records, section_title + page_number
   │  src/chunk.py               (identical to main: section- and page-aware chunks)
   ▼
clean/chunks.jsonl                48 chunks
   │  tools_build_vectors.py     (offline, once: multilingual-e5-small, 384 dims)
   ▼
data/index/{chunks.npy, sentences.npy, meta.json}
   │
   ▼  at query time — no model is loaded, the query is scored against committed vectors
BM25F (section×2, label×1, body×1, b=0.25) + char n-grams + precomputed sentence vectors
   │
   ▼
best sentence + [section — page N] → Streamlit card with its sources
```

`data/index/meta.json` pins the corpus hash, so stale vectors are refused instead of
silently reused (`ValueError: precomputed vectors are from a different corpus`).

## Run locally

```bash
pip install -r requirements.txt          # streamlit + numpy only
python3 scripts/clean_kb.py              # PDF -> data/clean_kb.jsonl
python3 src/chunk.py                     # -> clean/chunks.jsonl
python3 tools_build_vectors.py           # -> data/index/*.npy (needs sentence-transformers)
streamlit run app.py
```

No environment variable is required on this branch.

## Deploy

Streamlit Community Cloud, branch `no-llm`, `app.py`. Nothing secret is needed.

## Comparison with the LLM branch (`main`)

Same source document and the same questions; the chunk count is the one this branch ships, 48. If `main` has moved to a different chunking, read the two columns as two builds of the same document, not as one build with a switch.

| set | no-LLM (this branch) | LLM (`main`) |
|---|---|---|
| questions30 (4 out of scope) | 25/30 | 25/30 |
| holdout17 (Egyptian Arabic heavy) | 5/17 | **11/17** |
| traps5 (must refuse) | 1/5 | 2/5 strict · **4/5** widened |
| blind10 | 4/10 | **9/10** |
| cost per answer | $0, no key | $0 on the free tier, one embedding + one chat request |
| latency | ~0.2 s | ~15-35 s on the free tier (measured on the live demo), 6 s when the answer is cached |
| answer shape | quoted sentence, always from the file | written answer in the question's language, cited |

What the numbers say: extraction is competitive on English questions and cheap, but it
collapses on Egyptian Arabic (5/17) because picking one sentence out of a passage is a
reading task, and on traps (1/5) because it has no way to say "I don't know". The LLM
branch exists for those two columns, not for the easy ones.

## Known limitations

- One sentence cannot answer a question whose answer spans two sentences; the quoted
  sentence is right more often than it is complete.
- Refusal is threshold-based: `traps5` 1/5 means three out-of-scope questions get a
  nearby passage quoted at them instead of an "I don't know".
- The source PDF's Arabic table rows still contain a few reversed parentheses
  (`(Aya Nasser(`); the text is quoted as it appears in the file.

## Repo map

```
scripts/clean_kb.py     PDF -> data/clean_kb.jsonl (+ reports/clean_kb_report.md)
src/chunk.py            section- and page-aware chunks
src/rag.py              BM25F + char n-grams + static sentence vectors, extractive answer
src/ui.py               answer-state and source-row helpers
app.py                  Streamlit UI: answer card, sources, suggested questions
eval/                   question sets, runner, grading rules
data/index/             committed vectors + meta (no model at runtime)
```
