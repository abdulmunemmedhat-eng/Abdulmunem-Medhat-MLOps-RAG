# MLOps MENA RAG assistant - Phase 1 (local core)

Answers questions about the MLOps MENA community from the messy knowledge-base PDF,
citing the section and page. Phase 1 only: everything runs locally, no accounts, nothing
deployed.

## Pipeline

```
data/raw/mlops-mena-knowledge-base-messy.pdf
  └─ src/extract.py   3 extractors compared + hybrid extraction
  └─ src/normalize.py Arabic letters/digits, numbers, units, dates
  └─ src/clean.py     furniture, boilerplate, split tables, dedup, outdated
  └─ clean/kb.jsonl   clean blocks (also clean/kb.md, clean/flags.jsonl)
  └─ src/chunk.py     chunks with section title + page metadata -> clean/chunks.jsonl
  └─ src/rag.py       BM25 + multilingual-e5-small, RRF fusion, extractive answer
  └─ eval/run_eval.py 26 questions -> eval/results.csv + eval/results.md
```

## Why the extraction is hybrid

Plain extraction breaks the Arabic in this file. Measured on the whole PDF
(`python -m src.extract --compare`, full table in `reports/extractor_comparison.md`):

| extractor | Arabic words | avg Arabic word length | single-letter words | probe words found |
|---|---|---|---|---|
| pdftotext | 1182 | 2.58 | 33.9% | 7/25 |
| pymupdf | 1142 | 2.66 | 35.4% | 6/25 |
| pdfplumber | 687 | 1.49 | 67.8% | 0/25 |

Real Arabic averages ~4.5 characters per word; every extractor produces ~2.6, i.e. words
are broken by injected spaces, and pdfplumber additionally leaks 1578 presentation-form
characters. So no extractor keeps the Arabic intact. The pipeline therefore takes
Latin words, digits and table geometry from the PyMuPDF text layer (exact there) and
Arabic words from Tesseract OCR (`ara`, 300 dpi), masked to the regions where the text
layer actually contains Arabic letters. Arabic word order and spacing then come from OCR.

## Run

```bash
pip install pymupdf pdfplumber sentence-transformers torch --index-url https://download.pytorch.org/whl/cpu
sudo apt install tesseract-ocr poppler-utils   # tesseract + pdftotext
# data/tessdata/ara.traineddata is bundled (from tessdata_fast, Apache-2.0),
# together with the tesseract "tsv" config; the OCR result per page is cached in
# data/cache/ so the cleaning step also runs on a machine without tesseract

python -m src.extract --compare   # extractor comparison table
python -m src.clean               # -> clean/kb.jsonl, kb.md, flags.jsonl  (~90 s, OCR cached)
python -m src.chunk               # -> clean/chunks.jsonl
python -c "from src.rag import Rag; print(Rag().answer('مين مؤسسة المجتمع؟')['answer'])"
python eval/run_eval.py           # -> eval/results.md
```

## LLM layer (optional)

The pipeline answers without any model (extractive). If a key is set, the retrieved
passages are handed to a free-tier LLM that writes the answer from them only:

```bash
# SovereignEG (MENA inference API, OpenAI-compatible, billed in EGP)
export SOVEREIGNEG_API_KEY=sk-...
export SOVEREIGNEG_MODEL=SovereignEG/Qwen3.8-27B-FP8   # default; ids are case-sensitive
#   base URL used: https://backend.sovereigneg.com/v1  (-> /v1/chat/completions)
#   live model ids: curl -H "Authorization: Bearer $SOVEREIGNEG_API_KEY" \
#                        https://backend.sovereigneg.com/v1/models

# or Groq / Gemini / any OpenAI-compatible endpoint
export GROQ_API_KEY=...            # or GEMINI_API_KEY=...
export GROQ_MODEL=llama-3.3-70b-versatile      # optional, this is the default
export GEMINI_MODEL=gemini-2.0-flash           # optional, this is the default
# or any OpenAI-compatible endpoint (Ollama, vLLM, OpenRouter):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b LLM_API_KEY=-
#   LLM_BASE_URL may be the base (".../v1") or the full ".../chat/completions"
python -m src.ask "مين مؤسسة المجتمع؟"
```

What changes with a key:

* retrieval is untouched - same chunks, same section/page metadata;
* the model gets the top 6 passages, must answer only from them, and must end with
  `[SOURCE: <section> | page <n>]`;
* a reply of `NOT_FOUND` becomes the usual "I don't know" plus the community channels;
* a citation whose page is not one of the passages we sent is rejected, and the
  extractive answer is used instead - the model cannot invent a source;
* any provider error also falls back to the extractive answer, and the error is kept in
  the result (`llm_error`), so the bot never goes down because of a rate limit.

Without a key nothing is called: `llm.available()` is `None` and the extractive path
runs, through the same `Rag.answer()` API. Provider limits and pricing are the
provider's to state; nothing in the code depends on a specific quota, and every failure
degrades to the no-LLM path.

The LLM path was exercised end to end against a local stub server that speaks the same
protocol (`python eval/test_llm_layer.py`: normal reply, NOT_FOUND, invented page,
endpoint down, SovereignEG base-URL handling and default model, Gemini config), and it
has also been run against the real SovereignEG API: five questions in both modes, 5/5
correct with the model against 2/5 extractive, every citation checked against the PDF.
See `reports/llm_comparison.md`.

SovereignEG specifics, from their docs (sovereigneg.com/docs, /docs/quickstart,
/docs/integrations, read 13 Dec 2026):

* base URL `https://backend.sovereigneg.com/v1`; chat completions at
  `POST /v1/chat/completions`, `Authorization: Bearer sk-...`, standard OpenAI body;
* model ids are case-sensitive; the docs use `gpt-oss-20b` in the quickstart and
  `SovereignEG/Qwen3.8-27B-FP8` as the chat model in every integration guide;
  embeddings `SovereignEG/embeddinggemma-300m`; the full live list comes from
  `GET /v1/models` with a key;
* Responses/Assistants/Audio/Files/Batch/fine-tuning and the legacy completions
  endpoint are not available; supported sampling parameters vary per model;
* billing is in EGP: a new account starts at 0 EGP, with 20 EGP of welcome credit for
  30 days after phone verification. The assistant does not need this provider - without
  a key it answers extractively at $0 - so the project stays free unless someone chooses
  to spend credit on LLM answers.

## Evaluation

Full tables: `eval/results.md` (dev), `eval/validation_results.md`,
`eval/validation2_results.md` (held-out), `reports/llm_comparison.md` (same five questions
with and without the LLM). Summary of the runs made so far:

| set | questions | passed | note |
|---|---|---|---|
| dev | 26 | 19 | used for tuning, so a regression test rather than an accuracy estimate |
| held-out 1 | 14 | 9 | written after tuning, run once, frozen |
| held-out 2 | 14 | 5 | written after the refusal fix, run once, frozen |
| five questions, extractive | 5 | 2 | one answer partial |
| five questions, LLM (SovereignEG) | 5 | 5 | every citation checked against the PDF page |

The weakest part is out-of-scope detection without an LLM: the BM25 and dense score
distributions of in-scope and out-of-scope questions overlap, so a threshold cannot
separate them. With the LLM layer the same five questions are answered or refused
correctly, because the model reads the passages instead of a score.

## Deploy (Phase 2 - not built yet)

Nothing is deployed in this phase. The shape it is meant to take, per the brief:

1. `uvicorn` service exposing one endpoint that calls `Rag().answer(question)`; the
   `Rag` object is built once at start-up, not per request.
2. Telegram bot: a webhook handler that forwards the message text to the same function
   and replies with `answer`, which already carries the section and page.
3. Host it on a free tier (a small container host or Hugging Face Spaces), with
   `SOVEREIGNEG_API_KEY` (or another provider key) set as a secret environment variable,
   never in the repo.
4. Graders need only the bot username or the page URL.

The code is ready for that split (`Rag.answer` is the only entry point), but no host,
bot token or webhook has been set up or tested.

## Cost

All local: PyMuPDF, pdfplumber, Tesseract (ara), multilingual-e5-small (118M, CPU),
pure-Python BM25. No API, no key, $0/month. Embeddings are cached in `index/`.

## Status and limits (measured, not claimed)

* Cleaning pipeline: runs end to end on all 19 pages, 138 logged actions.
* Arabic line reconstruction: Arabic-Indic digits stay inside the Arabic run, stray
  punctuation no longer splits a sentence, a short Latin term inside an Arabic sentence
  stays in place, and OCR words that touch are joined ("أسيو ط" -> "أسيوط"). The workshop
  line now reads "ورشة أسيوط يوم ١٠ ديسمبر فى جامعة بدر بأسيوط" and the book-club
  presenter line reads "النقاش بالعربي (مصري) مع المصطلحات بالإنجليزية، والمقدّم م. أحمد عبدالعال".
* Retrieval: hybrid BM25 + e5-small, cross-lingual, works without a key.
* Answers: extractive - the quoted sentence comes from the cited chunk, so a citation
  always points at the chunk the sentence came from. No generation, so no invented facts.
* Dev test set: 26 questions (11 English, 8 MSA Arabic, 4 Egyptian Arabic, 4 out of scope).
  Latest run: 20/26 pass (EN 10/11, MSA 7/8, Egyptian 0/4, out of scope 4/4). This set was
  used for tuning, so it is a regression test, not an accuracy estimate.
* Held-out sets, measured separately and frozen (see `reports/validation_summary.md`):
  dev 19/26 (in-scope 15/22, out-of-scope 4/4), validation 1 9/14 (5/10, 4/4),
  validation 2 5/14 (3/10, 2/4). Out-of-scope detection is the weak part: the BM25 and
  dense score distributions of in-scope and out-of-scope questions overlap, so no
  threshold separates them cleanly. Those three runs were made before the Arabic
  reconstruction fix above and were not re-run afterwards (they are frozen).
  See `eval/results.md` for pass/fail per question.
  Remaining failures: e01 quotes the academy speakers list (page 8) where the founder is
  also named, instead of the team page (5); a01 answers a general sentence from the
  About page instead of the founder sentence; the four Egyptian-Arabic questions pick a
  sentence that shares a word with the question but is not the answer (g01 course price,
  g02 book-club presenter, g03 certificate rule, g04 where to ask). Retrieval is not the
  problem there: the answer sentences are in the index (e.g. "آية ناصر سلامة" on page 5,
  "كورس الـ MLOps Practitioner مجانى" on page 10); the sentence scorer is.
* Page numbers in this file: the printed footers on physical pages 16 and 17 are swapped
  (page 16 prints "Page 17 / 19", page 17 prints "Page 16 / 19"). Citations use the
  physical PDF page. The eval key was corrected for four questions after checking the PDF.
* The FAQ block is scrambled in the source; the pipeline keeps it whole and does not
  re-pair questions with answers.
* No LLM backend yet (Phase 2): a hosted free-tier model can be added behind
  `src/rag.py:answer` without changing retrieval.
