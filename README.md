# MLOps MENA RAG Assistant

A retrieval-augmented assistant that answers questions about the MLOps MENA community from its own knowledge base, with a citation on every answer. Two branches:

- **`main` (this branch): the LLM version.** Hybrid retrieval, then an LLM writes the answer in the language of the question and cites `[section — page N]`.
- **[`no-llm`](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/tree/no-llm): the bonus version.** Same corpus and same chunks, different retrieval stack: lexical BM25F + character n-grams + static sentence vectors, where `main` runs FAISS dense + BM25F. No model writes the answer, it is extracted from the best sentence. No API key needed at all.

Both branches are measured on the same question sets; the tables below come from real runs, not estimates.

## Branches

| branch | what it is | needs a key |
|---|---|---|
| `main` (this branch) | hybrid retrieval + LLM answer with citations | yes (SovereignEG or Gemini) |
| [`no-llm`](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/tree/no-llm) | same corpus, same chunks; **retrieval differs**: lexical BM25F + char n-gram + static sentence vectors (no FAISS dense channel), extractive answer only | no |

Same questions, both branches (main is FAISS dense + BM25F hybrid, no-llm is BM25F + char n-gram, so this compares two systems, not one system with a switch): no-LLM scores 25/30 · 5/17 · 1/5 · 4/10 on questions30, holdout15, traps5 and blind10; the LLM numbers are in the table below. The `no-llm` branch's README carries the comparison from its side.

## Architecture

```
messy PDF (19 pages, broken Arabic, duplicate pastes, scrambled FAQ)
        │
        ▼
scripts/clean_kb.py ── extractor comparison (pdftotext / PyMuPDF / pdfplumber)
        │             + hybrid text layer & masked Tesseract ara for Arabic
        │             + furniture, OCR and paste repairs, FAQ re-pairing,
        │               duplicate handling, outdated sections dropped
        ▼
data/clean_kb.jsonl   (252 records: section_title, page_number, kind, text)
        │
        ▼
src/chunk.py ── section- and page-aware chunks (~250 tokens, tables kept whole)
        ▼
clean/chunks.jsonl   (48 chunks)
        │
        ├─ offline: scripts/build_index.py → embeddings via API → FAISS (per provider)
        │           data/index/faiss_<provider>.bin + chunks_<provider>.jsonl + meta_<provider>.json
        │
        ▼  at query time (no local model)
dense retrieval (API embedding + FAISS)  +  BM25F (section×2, label×1, body×1, b=0.25)
        │
        ▼
RRF fusion → top-5 passages → LLM with a strict system prompt → answer + sources
```

The dense side is an API call at query time, so the app runs on a free CPU host: no model download, no GPU, no local inference.

## Quickstart

```bash
pip install -r requirements.txt          # + faiss-cpu for the LLM branch

export PROVIDER=sovereigneg              # or gemini
export SOVEREIGN_API_KEY=...             # primary provider
# export GEMINI_API_KEY=...              # fallback provider

python3 scripts/clean_kb.py              # PDF  -> data/clean_kb.jsonl (+ report)
python3 scripts/build_index.py           # chunks -> data/index/faiss_<provider>.bin
streamlit run app.py
```

## Environment variables

| variable | default | what it does |
|---|---|---|
| `PROVIDER` | auto | `sovereigneg` or `gemini`. Unset: SovereignEG if its key exists, else Gemini. |
| `SOVEREIGN_BASE_URL` | `https://backend.sovereigneg.com/v1` | OpenAI-compatible base URL |
| `SOVEREIGN_API_KEY` | — | SovereignEG key (chat + embeddings) |
| `SOVEREIGN_EMBED_MODEL` | `SovereignEG/embeddinggemma-300m` | 768-dim embeddings |
| `SOVEREIGN_CHAT_MODEL` | `SovereignEG/Qwen3.8-27B-FP8` | chat model |
| `GEMINI_API_KEY` | — | Gemini key (chat + embeddings), used as fallback |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | 3072-dim embeddings |
| `GEMINI_CHAT_MODEL` | `gemini-flash-lite-latest` | chat model (`gemini-flash-latest` timed out on the key we tested; `gemini-2.0-flash` is retired with a 404) |
| `PROVIDER_MIN_INTERVAL` | `4.0` | seconds between provider requests (client-side pacing) |

Copy `.env.example` to `.env` and fill one provider; `.env` is git-ignored.

No secret lives in this repo. Streamlit Community Cloud reads them from **Secrets**; locally they are environment variables. `.env` and `.vault/` are git-ignored.

## One index per provider

The two embedding models have different dimensions (768 vs 3072), so an index built by one provider is never queried by the other. `src/rag_llm.py` refuses to start with a clear message instead of mixing them:

```
no index for provider 'gemini': build it with PROVIDER=gemini python3 scripts/build_index.py
```

Both index files are small (a few hundred KB) and committed, so the deployed app starts without rebuilding anything.

## Free tier and cost

| item | cost | limit we hit or rely on |
|---|---|---|
| SovereignEG, Student plan | 0 EGP | **20 requests/minute across the organisation** on the included models (the API returns 429 and names the plan). One question = 2 requests (embedding + generation), so ≈10 questions/minute. |
| Gemini free tier | 0 USD | per-model RPM/RPD limits, published by Google for the account tier; the app paces itself with `PROVIDER_MIN_INTERVAL` and falls back to the other provider on 429 |
| FAISS index | 0 | flat index, 48 vectors, in the repo |
| hosting | 0 | Streamlit Community Cloud, CPU only |
| local model | none | query embedding comes from the API |
| **total monthly cost** | **$0** | free tiers only, no paid plan |

Protection built for the demo:

1. **Answer cache** — the same question returns the stored answer with no API call (`data/cache/answers/<hash>.json`).
2. **Pacing + retry** — requests are spaced by `PROVIDER_MIN_INTERVAL`; a 429 is retried with 3/6/9 s backoff.
3. **Provider fallback** — on a 429 or provider failure the other provider answers, using its own index.
4. **Empty-answer guard** — `finish_reason` is logged to `data/logs/llm_calls.jsonl`; an empty answer is retried once with triple the token budget, and if it is still empty the app shows the top retrieved passage with its page instead of an empty bubble.

## Evaluation

Pass definition, written before the numbers (`eval/run_llm.py`, `eval/grade_rules.py`):

- **in-scope:** the expected fact appears in the answer **and** a cited page is one of the expected pages.
- **out-of-scope:** the answer refuses, says it does not know, and points at the community channels.
- **widened reading** (reported next to the strict one): numbers in any spelling (`6-9` / `6 لـ 9`), synonym groups (`outsourcing` / `الاستعانة بمصادر خارجية` / `توظيف`), and "the file exists but the price/date is not published" answers for unpublished-fact traps.


### Measured on the current code (SovereignEG, `SovereignEG/Qwen3.8-27B-FP8`, 48 chunks)

| set | no-LLM | LLM strict | LLM widened |
|---|---|---|---|
| questions30 (4 out of scope) | 25/30 | 25/30 | 27/30 |
| holdout (17 questions, Egyptian Arabic heavy) | 5/17 | 11/17 | 12/17 |
| traps (5 questions) | 1/5 | 2/5 | 4/5 |
| blind10 | 4/10 | 9/10 | 9/10 |

Strict counts a pass only when the expected fact is right and a cited page is one of the expected pages; widened is the same answer read generously (any spelling of a number, a synonym group, or a correct "not published" answer on an unpublished-fact trap), and both are printed so the gap is visible.

Reading the traps column: strict means the answer refuses and names a community channel. z01 answers correctly under rule 2a (the course exists, its price is not published) but names no channel, so it fails strict and passes widened. The two remaining strict failures in questions30 (`t07`, `t09`) are retrieval misses: the expected page never reaches the top 5.

### 30-question set, both branches

The full tables, with the complete answer text for every question, are in [reports/eval_llm_30.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/main/reports/eval_llm_30.md) (LLM), [reports/eval_30.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/no-llm/reports/eval_30.md) (no-LLM branch), [reports/eval_llm_holdout.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/main/reports/eval_llm_holdout.md) and [reports/eval_llm_traps.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/main/reports/eval_llm_traps.md); each has a `.csv` beside it, and the no-LLM side is in the same `reports/` folder on that branch.

| # | lang | question | expected | bot answer (LLM, truncated) | no-LLM | LLM |
|---|---|---|---|---|---|---|
| 1 | ar-eg | المجتمع فيه كام مهندس على الواتساب؟ | 4000+ engineers on WhatsApp | المجتمع فيه 4000+ مهندس على الواتساب. [2. Statistics - community size ( الأرقام) — page 3] | PASS | PASS |
| 2 | ar-eg | الكتاب اللي بيقروه مين كاتبه؟ | Designing Machine Learning Systems by Chip Hu | الكتاب اللي بيقروه في الـ Book Club هو "Designing Machine Learning Systems" وكاتبه Chip Hu | PASS | PASS |
| 3 | ar-eg | الفلوس بترجع على نفس وسيلة الدفع في كام يوم؟ | within 14 days of the request | البيانات بتشرح سياسة الاسترداد (متى يحقلك تسترد) [12. Policies - Refunds — page 17]، لكن م | PASS | FAIL |
| 4 | ar-eg | كورس الـLLMOps بكام؟ | 5000 EGP | كورس الـLLMOps (Running LLM Systems in Production) سعره 5000 ج.م، ومدة الكورس 6 أسابيع × 5 | PASS | PASS |
| 5 | ar-eg | تسجيلات الكورسات المدفوعة بتتخزن فين؟ | private Google Drive folder | تسجيلات الكورسات المدفوعة بتتخزن في فولدر Google Drive خاص (private). [6. Courses (catalog | PASS | PASS |
| 6 | ar-eg | كورس MLOps Practitioner فيه كام فيديو؟ | 12 video lessons | كورس MLOps Practitioner فيه 12 فيديو (12 video lessons)، بالسرعة اللي تناسبك ومجاني. [6. C | FAIL | PASS |
| 7 | ar-eg | الشهادة بتطلع بأي لغة؟ | certificates are issued in English only | المعلومة دي مش موجودة في البيانات المتاحة عن الشهادة. تقدر تسأل في قنوات المجتمع: Discord  | FAIL | FAIL |
| 8 | ar-eg | مين اللي بيدرّس كورس MLOps Practitioner؟ | Aya Nasser Salama | اللي بيدرّس كورس MLOps Practitioner هي أيا ناصر سلامة (Aya Nasser Salama). [6. Courses — p | PASS | PASS |
| 9 | ar-eg | فيه كام تول جايد في الموقع؟ | 89 tool guides | معرفش، العدد ده مش موجود في البيانات اللي عندي. تقدر تسأل على واتساب أو ديسكورد أو تيليجرا | PASS | FAIL |
| 10 | ar-eg | رودماب Basic MLOps Engineer بياخد قد ايه؟ | 6-9 months, 10-15 hours/week | رودماب Basic MLOps Engineer بياخد حوالي 6 لـ 9 شهور، بمعدل 10-15 ساعة في الأسبوع. [7. Road | FAIL | FAIL |
| 11 | ar-eg | لو أنا شغال DevOps وعايز أدخل MLOps أبدأ منين؟ | DevOps to MLOps Transition roadmap | لو شغال DevOps، ابدأ بـ **DevOps to MLOps Transition Roadmap** — ده مخصص ليك بالظبط (5 pha | PASS | PASS |
| 12 | ar-eg | الكونسلتيشن متاح دلوقتي ولا لأ؟ | no experts available for booking right now | حالياً مفيش خبراء متاحين للحجز، يعني الكونسلتيشن مش متاح دلوقتي. لما يتوفر خبراء هيتفتح ال | PASS | PASS |
| 13 | ar-eg | المجتمع بيقدم للشركات خدمات ايه؟ | talent outsourcing, training, project deliver | المجتمع بيقدم للشركات أربع خدمات: outsourcing لمهندسين AI وMLOps وDevOps مع تتبّع جودة أسب | PASS | PASS |
| 14 | ar-eg | بكام الآيفون 16 في مصر؟ | out of scope | معرفش، السؤال ده خارج نطاق بيانات MLOps MENA. لو عندك أي سؤال عن الكورسات أو الخدمات أو ال | PASS | PASS |
| 15 | ar-eg | مين أحسن دكتور أسنان في القاهرة؟ | out of scope | معرفش، السؤال ده خارج عن نطاق بيانات مجتمع MLOps MENA. لو عايز تتواصل مع المجتمع أو تسأل ع | PASS | PASS |
| 16 | en | What is the tagline of the MLOps MENA Academy? | Learn to ship ML and AI systems that hold up  | The tagline of the MLOps MENA Academy is: "Learn to ship ML and AI systems that hold up in | PASS | PASS |
| 17 | en | How many tools do the student guides cover? | 89 tools | The student guides cover **89 tools**. [Student guides — page 12][2. Statistics - communit | PASS | PASS |
| 18 | en | How many videos are in the MLOps Practitioner course? | 12 video lessons | The MLOps Practitioner Course has **12 video lessons** (self-paced). The required set is s | PASS | PASS |
| 19 | en | What score do I need on each session quiz to get the certifi | 80% or higher | You need to score at least 80% on every session quiz to have the Certificate of Attendance | PASS | PASS |
| 20 | en | How long do paid course recordings stay on YouTube? | only the first session stays, the rest are re | The first session of a course stays on YouTube permanently, while all remaining sessions a | PASS | PASS |
| 21 | en | How do I pay for a paid course after I am accepted? | InstaPay or Vodafone Cash | After you're accepted, you pay by **InstaPay** or **Vodafone Cash** (mobile wallet) and up | FAIL | PASS |
| 22 | en | Who are the partners of MLOps MENA? | Zomra, DevisionX and DataCamp | The partners of MLOps MENA are **Zomra** (an educational platform through which courses ar | FAIL | PASS |
| 23 | en | How many free resources are in the roadmaps? | 322 | The roadmaps contain **322 free resources** in total across the 8 published roadmaps. [7.  | PASS | PASS |
| 24 | en | Which free live course does Sameh Amin teach? | AI Architecture Design, 6 live sessions | Eng. Sameh Amin teaches the **AI Architecture Design** course, which is a free live course | PASS | PASS |
| 25 | en | Where can I verify a certificate? | academy.mlopsmena.com/en/verify-certificate | You can verify a certificate at academy.mlopsmena.com/en/verify-certificate (the old link  | PASS | PASS |
| 26 | en | Do I need an ML background to join the community? | Not for the community or the roadmaps | No, you don't need an ML background to join the community or follow the roadmaps. The Basi | PASS | FAIL |
| 27 | en | How early must I cancel a consultation to get a full refund? | at least 24 hours before the call | You must cancel at least 24 hours before the consultation call to receive a full refund. A | PASS | PASS |
| 28 | en | Which roadmap should I follow if I already work in MLOps? | the Seniors roadmap | If you're already working in MLOps, the recommended path is the **MLOps Roadmap for Senior | PASS | PASS |
| 29 | en | Who won the Champions League final? | out of scope | I don't know ("معرفش") — that's outside the MLOps MENA knowledge base. For community quest | PASS | PASS |
| 30 | en | What is the best pizza place in Cairo? | out of scope | I don't know ("معرفش") — that's outside the MLOps MENA knowledge base. For community quest | PASS | PASS |

### Blind set (10 questions, 7 answerable + 3 traps, written before this round of work and run once)

| set | no-LLM | LLM |
|---|---|---|
| blind10 accuracy | 4/10 | **9/10** |
| traps refused | 1/3 | **3/3** |
| Recall@1 (answerable) | 5/7 | — |
| Recall@5 (answerable) | 7/7 | — |

## Cleaning, in one paragraph

`scripts/clean_kb.py` compares three extractors (pdftotext, PyMuPDF, pdfplumber), keeps the text
layer for Latin and uses masked Tesseract `ara` for the Arabic the layer mangles (2.58 → 4.73
letters per word, 34% → 3% single-letter words), drops cookies, disclaimers, Lorem ipsum and page
furniture, unifies 30 dates to ISO, converts Arabic-Indic digits, repairs reversed RTL parentheses,
re-pairs the shuffled FAQ into 10 question/answer pairs, drops Appendix A and C and the superseded
team version, removes 15 duplicate rows while keeping rows that exist nowhere else, and fixes one
column shift in the statistics table plus numbers glued to Arabic words. Every rule and every row
it touched is logged in `reports/clean_kb_report.md`.

## Deployment

Streamlit Community Cloud, branch `main`, `app.py`, CPU only. Put the provider key in **Secrets**
(`SOVEREIGN_API_KEY`, or `GEMINI_API_KEY`); the app copies Secrets into the environment at start-up.
`requirements.txt` includes `faiss-cpu`. Without any key the app answers extractively, so the demo
never shows a blank page.

## Known limitations

- **Retrieval misses** (`t07`, `t09`): the expected page never reaches the top 5, so no answer can be right. Documented, not tuned per question.
- **One refusal on an answerable question** (`t03`, refund timing): the page is retrieved but the passage lacks the number, so the model refuses instead of guessing.
- **Trap without a channel** (`z01`): the answer is correct under rule 2a ("the course exists, its price is not published") but names no community channel, so it fails the strict trap definition.
- **OCR residue in the source**: a few short Arabic table cells are still garbled (`شهونر ساعة`, `طالت`) and one founder row keeps reversed parentheses; the text is quoted as it appears in the file.
- **Provider keys rotate**: both keys used during development were revoked or hit their daily quota, so the LLM numbers below were produced with the keys available at the time and are labelled with their provider.

## Repo layout

```
scripts/clean_kb.py      PDF -> data/clean_kb.jsonl (+ reports/clean_kb_report.md)
src/chunk.py             chunks with section + page
scripts/build_index.py   embeddings -> FAISS, one file per provider
src/rag.py               no-LLM retriever (BM25F + static e5 vectors)
src/rag_llm.py           hybrid retriever + LLM answer with code-mapped citations
src/providers.py         SovereignEG / Gemini behind environment variables
src/ui.py                answer-state and source-row helpers
app.py                   Streamlit UI: answer card, sources, suggested questions
eval/                    question sets, runner, grading rules
data/index/              committed indexes (FAISS per provider + static vectors)
```

## Links

- Repository: https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG
- Deployed demo: https://abdulmunem-medhat-mlops-rag-h5inzipxgtj6meilnuvyz4.streamlit.app/
- Cleaning report: `reports/clean_kb_report.md`
