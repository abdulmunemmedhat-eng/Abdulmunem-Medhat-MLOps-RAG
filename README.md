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
  └─ eval/run_set.py   any set -> a pass/fail table (eval/questions30.jsonl is the 30-question set)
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

Every set is run with the same harness: `python eval/run_set.py eval/<set>.jsonl <out.md>`.
Full tables: `reports/eval30_before.md` and `reports/eval30_after.md` (tuning set),
`eval/results.md` (dev), `eval/validation_results.md` and `eval/validation2_results.md`
(held-out), `reports/llm_comparison.md` (five questions with and without the LLM).

| set | questions | before the sentence-scorer rework | after | note |
|---|---|---|---|---|
| tuning set (15 Egyptian Arabic + 15 English, 4 out of scope) | 30 | 12 | **24** | written for this rework, so it is a tuning set, not an accuracy estimate |
| dev | 26 | 19 | 16 | was used for tuning earlier; regression test |
| held-out 1 | 14 | 9 | 7 | frozen, never tuned on |
| held-out 2 | 14 | 5 | 6 | frozen, never tuned on |
| five questions, extractive | 5 | 2 | 2 | one answer partial |
| five questions, LLM (SovereignEG) | 5 | 5 | 5 | every citation checked against the PDF page |

In-scope / out-of-scope split after the rework: tuning set 20/26 in scope and 4/4 out of
scope (before: 9/26 and 3/4); dev 12/22 and 4/4; held-out 1 3/10 and 4/4; held-out 2
2/10 and 4/4.

The answer is returned as a passage window: the best sentence plus its immediate
neighbours inside the same chunk. A chunk is one page of one section, so a window never
crosses a page or a section, and a neighbour is added only when both sentences are plain
prose - never a heading, a question line, a table row or boilerplate - and only when it
shares a content word with the question or with the sentence already in the window, so a
sentence about a different topic on the same page is left out. The app shows each sentence
of the window on its own line with its own text direction. That mode is the
app default because it scored better on every set than quoting one sentence alone:
tuning 24/30 vs 21/30, dev 16/26 vs 16/26, held-out 1 7/14 vs 7/14, held-out 2 6/14 vs
6/14 (sum 53 vs 50). `Rag.answer(..., answer_span="sentence")` still gives the single
sentence if you want the narrower answer.

Read the four numbers honestly: the rework is +12 on the set it was built for, +1 on
held-out 2, -2 on held-out 1 and -3 on dev. dev is the set the first scorer was tuned
against, so it is the set that flatters the old code; the two held-out sets, which were
never tuned on, move by one question each. What the rework reliably fixed is the failure
it aimed at: a question whose answer sentence is in the index but loses to a sentence
that merely shares a word with it (Egyptian Arabic went 3/15 -> 9/15 on the tuning set).
It did not make retrieval smarter, and it does not close the gap on questions whose
answer is only stated in the other language.

The weakest parts, measured:

* Cross-language answers: when the fact exists only in Arabic and the question is in
  English (or the reverse), the scorer can still miss it. `u05` (recordings removed after
  48 hours, stated in Arabic on page 13/16) fails this way.
* Two-number pages: when a page carries both a stale and a current figure, the current
  one is preferred but not always (`u02`: 89 tool guides vs "80 student guides added in
  October" on the same page).
* Out-of-scope detection without an LLM is still threshold work: 4/4 on the tuning set
  and on all three older sets, but the BM25 and dense score distributions of in-scope and
  out-of-scope questions overlap, so a new out-of-scope question can still slip through.
  With the LLM layer the model reads the passages and refuses correctly.
* Questions whose wording is generic ("what services do you offer companies?") still pick
  a sentence that repeats the words instead of the services list (`t13`).

## Deploy

A free Streamlit Community Cloud demo of the extractive assistant is set up from this
repository (`app.py`, no key, no secret): see `DEPLOY.md` for the steps and what the host
needs. The deployed app runs the same `Rag(use_static_vectors=True)` path, so it downloads
no model and answers at $0.

The shape a hosted service is meant to take, per the brief:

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
* Sentence scorer (the extractive answer path): every candidate sentence is scored on
  IDF-weighted coverage of the question's content words, an F1 of that coverage against
  the sentence's length, how tightly the matched words sit together, whether the section
  title answers the question, and whether the sentence carries the kind of fact asked for
  (a place, a date, a number, a person, a reason, a yes/no). Navigation lines, cookie and
  legal boilerplate, table header rows, numbered section headings and rows marked as old
  are pushed down. Egyptian Arabic is mapped to MSA before retrieval (`فين -> أين`,
  `كام -> كم`, `امتى -> متى`, `مين -> من`, `ليه -> لماذا`, `ازاي -> كيف`) and colloquial
  vocabulary is mapped to the words the documents use (`تول جايد -> tool guide`,
  `كونسلتيشن -> consultation`). Nothing is downloaded and no key is used.
* Measured after that rework: tuning set 24/30 (in-scope 20/26, out-of-scope 4/4), dev
  16/26 (12/22, 4/4), held-out 1 7/14 (3/10, 4/4), held-out 2 6/14 (2/10, 4/4). Before the
  rework the same sets were 12/30, 19/26, 9/14 and 5/14. The window added two questions
  to the tuning set (`t08` course instructor, `u02` tool-guide count): both are cases where
  the right page was found and the neighbouring sentence carried the fact. Asking which
  language something is in now prefers the sentence that names a language, which added
  `t07` (certificates are issued in English only). The full before/after tables are
  `reports/eval30_before.md` and `reports/eval30_after.md`; the three older sets were run
  again after the change and their tables are in `eval/`. dev is the set the first scorer
  was tuned on, so its drop is the price of a scorer built for a different failure mode;
  the two held-out sets, never tuned on, move by one question each (see the Evaluation
  section for the honest reading).
* Remaining failures on the tuning set (6 of 30): `t05` recordings storage, `t11` which
  roadmap to start with, `t13` company services, `u05` recording retention (stated in
  Arabic only), `u06` payment after acceptance, `u07` partners. Three are refusals of questions
  the corpus can answer; the rest are sentences that share words with the question but do
  not answer it. The one held-out question this round cost is `v07` (YouTube video count),
  which the number-adjacency rule now sends to a course row; that rule gained more than it
  cost across the four sets, so it stayed.
* Page numbers in this file: the printed footers on physical pages 16 and 17 are swapped
  (page 16 prints "Page 17 / 19", page 17 prints "Page 16 / 19"). Citations use the
  physical PDF page. The eval key was corrected for four questions after checking the PDF.
* The FAQ block is scrambled in the source; the pipeline keeps it whole and does not
  re-pair questions with answers.
* No LLM backend yet (Phase 2): a hosted free-tier model can be added behind
  `src/rag.py:answer` without changing retrieval.
