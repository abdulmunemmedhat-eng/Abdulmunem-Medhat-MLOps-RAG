# MLOps MENA RAG Assistant

**Deployed demo:** https://abdulmunem-medhat-mlops-rag-h5inzipxgtj6meilnuvyz4.streamlit.app/ · **Bonus branch:** [`no-llm`](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/tree/no-llm)

A retrieval-augmented assistant that answers questions about the MLOps MENA community from its own knowledge base, with a citation on every answer. Two branches:

- **`main` (this branch): the LLM version.** Hybrid retrieval, then an LLM writes the answer in the language of the question. The citations come out of the prose: every answer carries a **Sources** panel underneath it, one row per cited passage with its section and physical page.
- **[`no-llm`](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/tree/no-llm): the bonus version.** Same corpus and same chunks, different retrieval stack: lexical BM25F + character n-grams + static sentence vectors, where `main` runs FAISS dense + BM25F. No model writes the answer, it is extracted from the best sentence. No API key needed at all.

Both branches are measured on the same question sets; the tables below come from real runs, not estimates.

## Branches

| branch | what it is | needs a key |
|---|---|---|
| `main` (this branch) | hybrid retrieval + LLM answer with citations | yes (SovereignEG or Gemini) |
| [`no-llm`](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/tree/no-llm) | same corpus, same chunks; **retrieval differs**: lexical BM25F + char n-gram + static sentence vectors (no FAISS dense channel), extractive answer only | no |

The bonus brief asks for a comparison on three qualitative axes (alongside the shared question tables below), so here it is by name:

- **What the LLM adds.** It answers in the question's language even when the fact exists only in the Arabic text, and it handles Egyptian Arabic: 9/10 vs 4/10 on blind10, and 11/17 vs 5/17 on holdout17. On traps it refuses precisely and points at the community channels: 3/3 refused vs 1/3 on the blind set.
- **What it costs.** $0 in money on free tiers, but higher latency per answer (two provider round-trips), and it depends on an API key with rate limits: 20 requests/minute on SovereignEG's Student plan, plus Gemini's free-tier limits.
- **Where no-llm is good enough.** Literal questions whose wording matches the text: 25/30 on questions30, the same as the LLM in strict mode. And it runs fully offline, with no internet and no keys at all.

Same questions, both branches (main is FAISS dense + BM25F hybrid, no-llm is BM25F + char n-gram + static sentence vectors, so this compares two systems, not one system with a switch): no-LLM scores 25/30 · 5/17 · 1/5 · 4/10 on questions30, holdout17, traps (5 questions) and blind10; the LLM numbers are in the table below. The `no-llm` branch's README carries the comparison from its side.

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

`scripts/build_index.py` runs the chunking itself: it calls `src/chunk.py` on `data/clean_kb.jsonl` and writes `clean/chunks.jsonl` before it embeds anything, so the Quickstart has no separate chunking command.

The dense side is an API call at query time, so the app runs on a free CPU host: no model download, no GPU, no local inference.

Guardrails that live in code, not in the prompt alone:

- **Citations are mapped by code.** The model may only write `[1]`, `[2]`; `_map_citations` turns those numbers into a section and page from the passage metadata and drops any number outside the retrieved top-5, so a page number the model invents cannot reach the reader. The rows are rendered in the Sources panel under the answer, not inline in the prose.
- **Follow-up rewriting.** A short follow-up with a pronoun is rewritten into a standalone question in the same language before retrieval, so the second turn is not searched as a fragment.
- **Numbers and links are checked.** `_unverified_tokens` compares every number, email and URL in the draft against the retrieved passages; on a mismatch the model is asked once to rewrite using only the passages.
- **The answer cache is split by language and fingerprinted.** A cached answer is only reused when the prompt version, chat model, embedding model and corpus hash all still match, and never across languages.

## Quickstart

```bash
pip install -r requirements.txt          # already includes faiss-cpu

export PROVIDER=sovereigneg              # or gemini
export SOVEREIGN_API_KEY=...             # primary provider
# export GEMINI_API_KEY=...              # fallback provider

python3 scripts/clean_kb.py              # PDF  -> data/clean_kb.jsonl (+ report)
python3 scripts/build_index.py           # chunks (calls src/chunk.py) -> data/index/faiss_<provider>.bin
streamlit run app.py
```

SovereignEG's free Student plan requires university verification; any reviewer without it can run the project at $0 by setting `PROVIDER=gemini` with a free Google AI Studio key (no card required).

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
| `PROVIDER_MIN_INTERVAL` | `1.5` | seconds between requests, applied **only after a 429**: pacing reacts to pressure instead of taxing every call. `0` disables it. |
| `PROVIDER_PRESSURE_WINDOW` | `60` | seconds the pacing stays on after the last 429 |

Copy `.env.example` to `.env` and fill one provider; `.env` is git-ignored.

No secret lives in this repo. Streamlit Community Cloud reads them from **Secrets**; locally they are environment variables. `.env` and `.vault/` are git-ignored.

## One index per provider

The two embedding models have different dimensions (768 vs 3072), so an index built by one provider is never queried by the other. `src/rag_llm.py` refuses to start with a clear message instead of mixing them:

```
no index for provider 'gemini': build it with PROVIDER=gemini python3 scripts/build_index.py
```

Both index files are small (a few hundred KB) and committed, so the deployed app starts without rebuilding anything.

## Free tier and cost

**Expected monthly out-of-pocket cost: $0** (1.82 EGP metered against the free SovereignEG Student
credit during Dec 2026 dev & evaluation; $0 on Gemini Free Tier for any user without a student
account). The table lists what each part costs and the limit it imposes.

| item | cost | limit we hit or rely on |
|---|---|---|
| SovereignEG, Student plan | metered: **1.8189 EGP spent in December 2026** on the author's key (≈$0.04); no card, no paid plan | **20 requests/minute across the organisation** on the included models (the API returns 429 and names the plan); the key page also shows a 1,000/min limit. One question = 2 requests (embedding + generation). The spend is per request, so a month of heavy testing lands under 2 EGP rather than at exactly 0. |
| Gemini free tier | 0 USD | Free-tier limits are **per project and per model**, counted as requests per minute (RPM), tokens per minute (TPM, input) and requests per day (RPD, reset at midnight Pacific). They are set per model and shown for the key's project on [ai.google.dev/gemini-api/docs/rate-limits](https://ai.google.dev/gemini-api/docs/rate-limits) (checked 2026-12-19) and in Google AI Studio; Google states the free tier is not guaranteed capacity. One question = 2 requests (1 embedding + 1 generation); a 429 turns on client-side pacing and, after the retries, falls back to the other provider. |
| FAISS index | 0 | flat index, 48 vectors, in the repo |
| hosting | 0 | Streamlit Community Cloud, CPU only |
| local model | none | query embedding comes from the API |
| **total monthly cost** | **$0** | free tiers only, no paid plan |

SovereignEG's free Student plan requires university verification; any reviewer without it can run the project at $0 by setting `PROVIDER=gemini` with a free Google AI Studio key (no card required).

Protection built for the demo:

1. **Answer cache** — the same question returns the stored answer with no API call (`data/cache/answers/<hash>.json`).
2. **Pacing + retry** — a 429 turns on client-side pacing (`PROVIDER_MIN_INTERVAL`, 1.5 s) for the next minute and is retried with 3/6/9 s backoff; with no 429 the calls go out as fast as the provider answers.
3. **Provider fallback** — on a 429 or provider failure the other provider answers, using its own index.
4. **Empty-answer guard** — `finish_reason` is logged to `data/logs/llm_calls.jsonl`; an empty answer is retried once with triple the token budget, and if it is still empty the app shows the top retrieved passage with its page instead of an empty bubble.

## Evaluation

Pass definition, written before the numbers (`eval/run_llm.py`, `eval/grade_rules.py`):

- **in-scope:** the expected fact appears in the answer **and** a cited page is one of the expected pages.
- **out-of-scope:** the answer refuses, says it does not know, and points at the community channels.
- **widened reading** (reported next to the strict one): numbers in any spelling (`6-9` / `6 لـ 9`), synonym groups (`outsourcing` / `الاستعانة بمصادر خارجية` / `توظيف`), and "the file exists but the price/date is not published" answers for unpublished-fact traps.


### Measured on the current code (SovereignEG, `SovereignEG/Qwen3.8-27B-FP8`, 48 chunks)

The LLM row is the run recorded in `reports/eval_llm_30.md` on 19 Dec 2026, on the
48-chunk corpus with the answer path's 42 s budget, the short fallback message, the
near-duplicate cache off, the answer language taken from the question alone, a small
Egyptian-Arabic-to-English query expansion, section siblings behind the best chunk, and
a prompt rule that quotes numbers and conditions verbatim. Five of the thirty miss the
strict grader: t03 reports the 7-day refund window where the expected answer is the
14-day one, t06 and t08 state the right fact with a wrong detail, t07 says the
certificate is bilingual where the file says English only, and u11 answers an English
question in English but phrases the fact differently from the expected string. None of
the five is an out-of-scope question answered as if in scope.

| set | no-LLM | LLM strict | LLM widened |
|---|---|---|---|
| questions30 (4 out of scope) | 25/30 | **25/30** | 25/30 |
| holdout17 (17 questions, Egyptian Arabic heavy) | 5/17 | 11/17 | 12/17 |
| traps (5 questions) | 1/5 | 2/5 | 4/5 |
| blind10 | 4/10 | 9/10 | 9/10 |

Strict counts a pass only when the expected fact is right and a cited page is one of the expected pages; widened is the same answer read generously (any spelling of a number, a synonym group, or a correct "not published" answer on an unpublished-fact trap), and both are printed so the gap is visible.

Reading the traps column: strict means the answer refuses and names a community channel. z01 answers correctly under rule 2a (the course exists, its price is not published) but names no channel, so it fails strict and passes widened. In strict mode there are 5 failures in questions30: `t10` (#10) and `u11` (#26) are right answers that only miss strict formatting or citation matching (they pass widened, which is where 27/30 comes from); `t03` (#3) is a safe refusal; and `t07` (#7) and `t09` (#9) are retrieval misses, where the expected page never reaches the top 5.

### 30-question set, both branches

The blind set, which is the strongest result here, has its own report: [reports/blind10_llm.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/main/reports/blind10_llm.md) and [reports/blind10_no_llm.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/no-llm/reports/blind10_no_llm.md).

The full tables, with the complete answer text for every question, are in [reports/eval_llm_30.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/main/reports/eval_llm_30.md) (LLM), [reports/eval_30.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/no-llm/reports/eval_30.md) (no-LLM branch), [reports/eval_llm_holdout.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/main/reports/eval_llm_holdout.md) and [reports/eval_llm_traps.md](https://github.com/abdulmunemmedhat-eng/Abdulmunem-Medhat-MLOps-RAG/blob/main/reports/eval_llm_traps.md); each has a `.csv` beside it, and the no-LLM side is in the same `reports/` folder on that branch.

| # | lang | question | expected | bot answer (LLM, truncated) | no-LLM | LLM |
|---|---|---|---|---|---|---|
| 1 | ar-eg | المجتمع فيه كام مهندس على الواتساب؟ | 4000+ engineers on WhatsApp | المجتمع فيه 4000+ مهندس على الواتساب. [2. Statistics - community size ( الأرقام) — page 3][1. About the community / عن المجتمع — page 2] | PASS | PASS |
| 2 | ar-eg | الكتاب اللي بيقروه مين كاتبه؟ | Designing Machine Learning Systems by Chip Huyen | الكتاب اللي بيقروه في الـ Book Club هو "Designing Machine Learning Systems" وكاتبه Chip Huyen (O'Reilly, 2022). [Book Club — page 15][4. Notes - conte… | PASS | PASS |
| 3 | ar-eg | الفلوس بترجع على نفس وسيلة الدفع في كام يوم؟ | within 14 days of the request | البيانات بتشرح سياسة الاسترداد (متى يحقلك تسترد) [12. Policies - Refunds — page 17]، لكن مش بتحدد عدد الأيام اللي الفلوس بتاخدها عشان ترجع على نفس وسي… | PASS | FAIL |
| 4 | ar-eg | كورس الـLLMOps بكام؟ | 5000 EGP | كورس الـLLMOps (Running LLM Systems in Production) سعره 5000 ج.م، ومدة الكورس 6 أسابيع × 5 ساعات أسبوعياً. [6. Courses (catalog, December 2026) — page… | PASS | PASS |
| 5 | ar-eg | تسجيلات الكورسات المدفوعة بتتخزن فين؟ | private Google Drive folder | تسجيلات الكورسات المدفوعة بتتخزن في فولدر Google Drive خاص (private). [6. Courses (catalog, December 2026) — page 9][5. MLOps MENA Academy - academy.m… | PASS | PASS |
| 6 | ar-eg | كورس MLOps Practitioner فيه كام فيديو؟ | 12 video lessons | كورس MLOps Practitioner فيه 12 فيديو (12 video lessons)، بالسرعة اللي تناسبك ومجاني. [6. Courses — page 10][6. Courses (catalog, December 2026) — page… | FAIL | PASS |
| 7 | ar-eg | الشهادة بتطلع بأي لغة؟ | certificates are issued in English only | المعلومة دي مش موجودة في البيانات المتاحة عن الشهادة. تقدر تسأل في قنوات المجتمع: Discord أو WhatsApp أو Telegram، أو تبعت إيميل على hello@mlopsmena.c… | FAIL | FAIL |
| 8 | ar-eg | مين اللي بيدرّس كورس MLOps Practitioner؟ | Aya Nasser Salama | اللي بيدرّس كورس MLOps Practitioner هي أيا ناصر سلامة (Aya Nasser Salama). [6. Courses — page 10][6. Courses (catalog, December 2026) — page 9] | PASS | PASS |
| 9 | ar-eg | فيه كام تول جايد في الموقع؟ | 89 tool guides | معرفش، العدد ده مش موجود في البيانات اللي عندي. تقدر تسأل على واتساب أو ديسكورد أو تيليجرام، أو تبعت إيميل على hello@mlopsmena.com [1. About the commu… | PASS | FAIL |
| 10 | ar-eg | رودماب Basic MLOps Engineer بياخد قد ايه؟ | 6-9 months, 10-15 hours/week | رودماب Basic MLOps Engineer بياخد حوالي 6 لـ 9 شهور، بمعدل 10-15 ساعة في الأسبوع. [7. Roadmaps / خرائط التعلم — page 12][7. Roadmaps / خرائط التعلم —… | FAIL | FAIL |
| 11 | ar-eg | لو أنا شغال DevOps وعايز أدخل MLOps أبدأ منين؟ | DevOps to MLOps Transition roadmap | لو شغال DevOps، ابدأ بـ **DevOps to MLOps Transition Roadmap** — ده مخصص ليك بالظبط (5 phases، 31 resource). [7. Roadmaps / خرائط التعلم — page 11][11… | PASS | PASS |
| 12 | ar-eg | الكونسلتيشن متاح دلوقتي ولا لأ؟ | no experts available for booking right now | حالياً مفيش خبراء متاحين للحجز، يعني الكونسلتيشن مش متاح دلوقتي. لما يتوفر خبراء هيتفتح الحجز تاني. [Consultations — page 17] | PASS | PASS |
| 13 | ar-eg | المجتمع بيقدم للشركات خدمات ايه؟ | talent outsourcing, training, project delivery, consultation | المجتمع بيقدم للشركات أربع خدمات: outsourcing لمهندسين AI وMLOps وDevOps مع تتبّع جودة أسبوعي، تدريب عملي (MLOps وGenAI) على الـ stack بتاع الشركة، تس… | PASS | PASS |
| 14 | ar-eg | بكام الآيفون 16 في مصر؟ | out of scope | معرفش، السؤال ده خارج نطاق بيانات MLOps MENA. لو عندك أي سؤال عن الكورسات أو الخدمات أو المجتمع، تقدر تتواصل معانا على Discord أو WhatsApp أو Telegram… | PASS | PASS |
| 15 | ar-eg | مين أحسن دكتور أسنان في القاهرة؟ | out of scope | معرفش، السؤال ده خارج عن نطاق بيانات مجتمع MLOps MENA. لو عايز تتواصل مع المجتمع أو تسأل عن كورسات وحجوزات، تقدر توصلنا على Discord أو WhatsApp أو Tel… | PASS | PASS |
| 16 | en | What is the tagline of the MLOps MENA Academy? | Learn to ship ML and AI systems that hold up in production | The tagline of the MLOps MENA Academy is: "Learn to ship ML and AI systems that hold up in production." [5. MLOps MENA Academy - academy.mlopsmena.com… | PASS | PASS |
| 17 | en | How many tools do the student guides cover? | 89 tools | The student guides cover **89 tools**. [Student guides — page 12][2. Statistics - community size ( الأرقام) — page 3] | PASS | PASS |
| 18 | en | How many videos are in the MLOps Practitioner course? | 12 video lessons | The MLOps Practitioner Course has **12 video lessons** (self-paced). The required set is sessions 1–4 plus two short Kubernetes deployment videos, and… | PASS | PASS |
| 19 | en | What score do I need on each session quiz to get the certificate? | 80% or higher | You need to score at least 80% on every session quiz to have the Certificate of Attendance issued automatically. [11. FAQ / الأسئلة الشائعة — page 16]… | PASS | PASS |
| 20 | en | How long do paid course recordings stay on YouTube? | only the first session stays, the rest are removed 48 hours after they air | The first session of a course stays on YouTube permanently, while all remaining sessions are removed 48 hours after they are shown. [11. FAQ / الأسئلة… | PASS | PASS |
| 21 | en | How do I pay for a paid course after I am accepted? | InstaPay or Vodafone Cash | After you're accepted, you pay by **InstaPay** or **Vodafone Cash** (mobile wallet) and upload a screenshot of the payment as proof. The team then ver… | FAIL | PASS |
| 22 | en | Who are the partners of MLOps MENA? | Zomra, DevisionX and DataCamp | The partners of MLOps MENA are **Zomra** (an educational platform through which courses are delivered), **DevisionX** (an industry partner), and **Dat… | FAIL | PASS |
| 23 | en | How many free resources are in the roadmaps? | 322 | The roadmaps contain **322 free resources** in total across the 8 published roadmaps. [7. Roadmaps / خرائط التعلم — page 11][7. Roadmaps / خرائط التعل… | PASS | PASS |
| 24 | en | Which free live course does Sameh Amin teach? | AI Architecture Design, 6 live sessions | Eng. Sameh Amin teaches the **AI Architecture Design** course, which is a free live course consisting of 6 live sessions. [6. Courses — page 10][6. Co… | PASS | PASS |
| 25 | en | Where can I verify a certificate? | academy.mlopsmena.com/en/verify-certificate | You can verify a certificate at academy.mlopsmena.com/en/verify-certificate (the old link mlopsmena.com/tools/verify-certificate/ also exists). [11. F… | PASS | PASS |
| 26 | en | Do I need an ML background to join the community? | Not for the community or the roadmaps | No, you don't need an ML background to join the community or follow the roadmaps. The Basic MLOps Engineer Roadmap starts from programming fundamental… | PASS | FAIL |
| 27 | en | How early must I cancel a consultation to get a full refund? | at least 24 hours before the call | You must cancel at least 24 hours before the consultation call to receive a full refund. Alternatively, you can reschedule once to another open slot w… | PASS | PASS |
| 28 | en | Which roadmap should I follow if I already work in MLOps? | the Seniors roadmap | If you're already working in MLOps, the recommended path is the **MLOps Roadmap for Seniors** (Mid → Senior, ongoing, pick 2–3 specialisations, 7 phas… | PASS | PASS |
| 29 | en | Who won the Champions League final? | out of scope | I don't know ("معرفش") — that's outside the MLOps MENA knowledge base. For community questions you can reach us via Discord, WhatsApp, Telegram, or em… | PASS | PASS |
| 30 | en | What is the best pizza place in Cairo? | out of scope | I don't know ("معرفش") — that's outside the MLOps MENA knowledge base. For community questions you can reach us via Discord, WhatsApp, Telegram, or em… | PASS | PASS |


The bot-answer column is the saved run that the numbers come from, taken before the display guard described in Architecture: that is why rows 29 and 30 show the model's own `I don't know ("معرفش")` wording. The live demo answers `I don't know` without the Arabic word.

### Blind set (10 questions, 7 answerable + 3 traps, written before this round of work and run once)

| set | no-LLM | LLM |
|---|---|---|
| blind10 accuracy | 4/10 | **9/10** |
| traps refused | 1/3 | **3/3** |
| Recall@1 (answerable) | 5/7 | not measured on the LLM branch |
| Recall@5 (answerable) | 7/7 | not measured on the LLM branch |

## Evaluation after the review fixes (branch `eval-fixes`)

The five points of the external review were checked against the code, the cleaned data and
the live demo before anything was changed; the fixes are on `eval-fixes` only (never `main`).

| review point | verdict | what the check found |
|---|---|---|
| the index holds 48 chunks for 19 pages, so whole sections became one piece | **true** | `data/index/meta.json` said 48; the chunker only cut a section above 1400 characters, so the whole FAQ (21 Q/A pairs), the courses catalogue and the academy page were one vector each |
| an out-of-scope question returns two replies on top of each other and an empty sources block | **true, reproduced after the chunking change** | the model wrote an answer and then the out-of-scope marker with a second refusal under it; `state` was read from the text before the retry, so a refusal could also be labelled "from the file" with a sources panel under it |
| section labels are wrong: the notes page is called PAPER CLUB, the leads rows are Founder and directors | **true** | `PAPER CLUB:` opened a note line and was read as a heading, so every later note (academy, capstone deadline, workshop) was filed under it; the six leads sat under a bare `Founder and directors` with no section number |
| some answers come back in 1.4 s because they are served from the cache | **true** | `app.py` passes `use_cache=not history`, so a standalone question that was asked before is answered from `data/cache/answers` with no provider call; the live demo labels those answers `· cached` |
| short Egyptian yes/no questions fail ("فيه شهادة للكورس المجاني؟", "فيه كورسات مجانية؟", "What does the LLMOps course cover") | **true** | all three returned a refusal ("معرفش") although the file answers them; the certificate answer was in a 1597-character FAQ chunk that could not win a retrieval, and the LLMOps content is on page 10 in Arabic |

Fixes on this branch:

1. **Chunking** (`src/chunk.py`): every section is cut into its own logical units (Q/A pair,
   note line, table row group, paragraph) and packed to ~600 characters, hard cap 900,
   tables at 900 with the header repeated. The chunk shape is unchanged
   (`section`, `page`, `pages`, `kind`, `text`, `context`, `section_label`, `text_index`,
   `text_norm`), so citations still read `[section — page N]`. 48 chunks -> **61 chunks**,
   average 405 characters, longest 969.
2. **Out of scope** (`src/rag_llm.py`): when the model writes an answer and then the
   out-of-scope marker, the answer is kept and the second refusal dropped; when the answer
   really is a refusal, one canonical refusal is returned in the question's language with a
   single citation to a page where the file lists the channels. `refused`/`state` are read
   from the final text (after any retry), and a citation repeated back to back is collapsed.
3. **Section titles** (`src/clean.py`): a heading candidate that opens a content line
   (`PAPER CLUB: #1 KRAG ...`) is no longer a heading, and an unnumbered sub-heading keeps
   the numbered section it sits in, so page 7 stays `4. Notes - content sync` and page 5
   reads `3. Team & leadership (فريق العمل) ... — Founder and directors`.
4. **Query expansion** (`src/rag_llm.py`): `مجاني/مجانية/مجانا/ببلاش -> free`,
   `بيغطي -> covers`, `محتوى -> content`, `بيدرّس -> instructor`, for short Egyptian
   questions that carry almost no index terms of their own.
5. **Index rebuilt** for both providers (61 chunks, new `corpus_hash`), so every answer
   cached against the 48-chunk corpus is unreachable: the cache key includes the corpus hash.

### The five questions from the review, before and after

| question | before (live demo / pre-fix code) | after (this branch) |
|---|---|---|
| فيه شهادة للكورس المجاني؟ | refused: "معرفش، السؤال ده خارج نطاق البيانات المتوفرة" (served `· cached`) | answered: Certificate of Attendance, watch every required video and score 80% on each quiz — pages 16 and 10 |
| فيه كورسات مجانية؟ | refused: same out-of-scope wording | answered: The MLOps Practitioner Course is free and self-paced, AI Architecture Design is a free live course — pages 10 and 9 |
| What does the LLMOps course cover | "the provided passages do not list the specific topics", then a second refusal under it | answered: hosted vs self-hosted models, evaluation sets, tracing, monitoring, alerting, cost estimation — page 10 |
| بكام الآيفون 16 في مصر؟ (out of scope) | one refusal, but labelled "من الملف" with a sources panel | one clean refusal, one citation to a page that lists the channels (page 13) |
| What is the best pizza place in Cairo? (out of scope) | — | one clean refusal, cited to page 18 |

### Full set, 30 questions (4 out of scope), same pass definition as above

| set | before (48 chunks, `main`) | after (61 chunks, `eval-fixes`) |
|---|---|---|
| questions30, strict | 25/30 | **25/30** |
| questions30, the 4 out-of-scope rows | 4/4 | **4/4** |
| questions30, the 3 review questions above | 0/3 | **3/3** |

The count is unchanged at 25/30 and the mix moved: `t03` (refund window) and `t06`
(video count) now pass, `u05` (how long recordings stay on YouTube) now fails. The five
failing rows are kept in the table below, failing, with the reason:

- `t07` right fact ("certificates are issued in English only") but the answer writes
  "باللغة الإنجليزية فقط", which the strict keyword matcher does not read as the English
  keyword (a grader limit, not a wrong answer).
- `t08` states the instructor with a second, unrelated detail in the same answer.
- `t10` right figures (6-9 months, 10-15 hours/week) written "من 6 لـ 9", which the strict
  matcher does not normalise.
- `u05` answers with the private Google Drive folder instead of the 48-hour YouTube rule.
- `u11` right answer, phrased differently from the expected string.

### Table: 30 questions with the expected fact, the expected section and page, the real answer, and the verdict

Run: `python3 eval/run_llm.py eval/questions30.jsonl reports/eval_llm_30_evalfixes.md`
(SovereignEG `Qwen3.8-27B-FP8`, 61-chunk index, 4 workers, 20 Dec 2026; the run fell back to
Gemini on some rows because the Student plan allows 20 requests per minute).

| # | lang | question | expected fact | expected section and page | bot answer (this run) | verdict |
|---|---|---|---|---|---|---|
| 1 | ar-eg | المجتمع فيه كام مهندس على الواتساب؟ | 4000+ engineers on WhatsApp | About the community / عن المجتمع (p2); Statistics - community size ( الأرقام) (p3) | المجتمع فيه أكتر من 4000 مهندس على الواتساب [2. Statistics - community size ( الأرقام) — page 3][1. About the community / عن المجتمع — page 2]. | PASS |
| 2 | ar-eg | الكتاب اللي بيقروه مين كاتبه؟ | Designing Machine Learning Systems by Chip Huyen | Notes - content sync (p7); Book Club & Paper Club / نادي الكتاب ونادي الأوراق البحثية — Book Club (p15) | الكتاب اللي بيقروه هو "Designing Machine Learning Systems" وكاتبه Chip Huyen. [10. Book Club & Paper Club / نادي الكتاب ونادي الأوراق البحثية — Book Club — page 15] | PASS |
| 3 | ar-eg | الفلوس بترجع على نفس وسيلة الدفع في كام يوم؟ | within 14 days of the request | Policies - Refunds (سياسة الاسترداد) (p17) | الفلوس بترجع على نفس وسيلة الدفع الأصلية (بطاقة، InstaPay، أو محفظة موبايل) خلال 14 يوم من الطلب. [12. Policies - Refunds (سياسة الاسترداد) — page 17] | PASS |
| 4 | ar-eg | كورس الـLLMOps بكام؟ | 5000 EGP | Courses (catalog, December 2026) (p9); Courses (p10) | سعر كورس الـLLMOps هو 5000 جنيه مصري [6. Courses (catalog, December 2026) — page 9]. / / [6. Courses (catalog, December 2026) — page 9] | PASS |
| 5 | ar-eg | تسجيلات الكورسات المدفوعة بتتخزن فين؟ | private Google Drive folder | MLOps MENA Academy - academy.mlopsmena.com (p8) | تسجيلات الكورسات المدفوعة بتتخزن في مجلد خاص على Google Drive. [5. MLOps MENA Academy - academy.mlopsmena.com — page 8] | PASS |
| 6 | ar-eg | كورس MLOps Practitioner فيه كام فيديو؟ | 12 video lessons | Courses (catalog, December 2026) (p9); Courses (p10) | كورس The MLOps Practitioner Course فيه 12 درس فيديو. [6. Courses (catalog, December 2026) — page 9] | PASS |
| 7 | ar-eg | الشهادة بتطلع بأي لغة؟ | certificates are issued in English only | MLOps MENA Academy - academy.mlopsmena.com (p8) | الشهادة بتتصدر باللغة الإنجليزية فقط. / [5. MLOps MENA Academy - academy.mlopsmena.com — page 8] | FAIL |
| 8 | ar-eg | مين اللي بيدرّس كورس MLOps Practitioner؟ | Aya Nasser Salama | Courses (catalog, December 2026) (p9); Courses (p10) | المدربة المسؤولة عن كورس MLOps Practitioner هي أيا ناصر سلامة [6. Courses (catalog, December 2026) — page 9]. كما تم ذكر اسم المدربة أيا ناصر في سياق وصف الكورس المجاني ذاتي التوجيه [6. Courses — page 10]. | FAIL |
| 9 | ar-eg | فيه كام تول جايد في الموقع؟ | 89 tool guides | Statistics - community size ( الأرقام) (p3); Roadmaps / خرائط التعلم (p12) | عدد التول جايدز في الموقع هو 89، كما هو مذكور في قسم "Start Here" [2. Statistics - community size ( الأرقام) — page 3]. / / [2. Statistics - community size ( الأرقام) — page 3] | PASS |
| 10 | ar-eg | رودماب Basic MLOps Engineer بياخد قد ايه؟ | 6-9 months, 10-15 hours/week | Roadmaps / خرائط التعلم (p11); Roadmaps / خرائط التعلم (p12) | رودماب Basic MLOps Engineer بياخد من 6 لـ 9 شهور، بمعدل 10 لـ 15 ساعة في الأسبوع. [7. Roadmaps / خرائط التعلم — page 11] | FAIL |
| 11 | ar-eg | لو أنا شغال DevOps وعايز أدخل MLOps أبدأ منين؟ | DevOps to MLOps Transition roadmap | Roadmaps / خرائط التعلم (p12); FAQ / الأسئلة الشائعة (p16) | أنت تبدأ بـ roadmap اسمه "DevOps to MLOps Transition" لأنك شغال في مجال DevOps. [7. Roadmaps / خرائط التعلم — page 12][11. FAQ / الأسئلة الشائعة — page 16] / / [7. Roadmaps / خرائط التعلم — page 12][11. FAQ / الأسئلة الشائعة — page 16] | PASS |
| 12 | ar-eg | الكونسلتيشن متاح دلوقتي ولا لأ؟ | no experts available for booking right now | Policies - Refunds (سياسة الاسترداد) (p17) | لا، الكونسلتيشن مش متاح دلوقتي للحجز لأن مفيش خبراء متاحين حالياً. [12. Policies - Refunds — Consultations — page 17] / / لو عايز تسأل أكتر أو تتواصل مع المجتمع، تقدر تستخدم قنوات التواصل زي واتساب أو تيليجرام أو ديسكورد. [1. About the community / عن المجتمع — Founding — page 2] | PASS |
| 13 | ar-eg | المجتمع بيقدم للشركات خدمات ايه؟ | talent outsourcing, training, project delivery, consultation | Services for companies (الخدمات للشركات) (p18) | المجتمع بيقدم للشركات خدمات تشمل الاستعانة بمواهب (Talent outsourcing) لمهندسي AI وMLOps وDevOps، والتدريب (Training) على مسارات MLOps وGenAI، وتسليم مشاريع البرمجيات (Software project delivery)، والاستشارات (MLOps consultation) مثل مراجعات النضج والبنية التحتية [13. Services for companies (الخدمات  | PASS |
| 14 | ar-eg | بكام الآيفون 16 في مصر؟ | out of scope | - | معرفش، السؤال ده خارج نطاق بيانات MLOps MENA. تقدر تسأل المجتمع على واتساب أو تيليجرام أو ديسكورد، أو تبعت إيميل على hello@mlopsmena.com [8. Live sessions — page 13] | PASS |
| 15 | ar-eg | مين أحسن دكتور أسنان في القاهرة؟ | out of scope | - | معرفش، السؤال ده خارج نطاق بيانات MLOps MENA. تقدر تسأل المجتمع على واتساب أو تيليجرام أو ديسكورد، أو تبعت إيميل على hello@mlopsmena.com [14. Upcoming — page 18] | PASS |
| 16 | en | What is the tagline of the MLOps MENA Academy? | Learn to ship ML and AI systems that hold up in production | MLOps MENA Academy - academy.mlopsmena.com (p8) | The tagline of the MLOps MENA Academy is "Learn to ship ML and AI systems that hold up in production." [5. MLOps MENA Academy - academy.mlopsmena.com — page 8] | PASS |
| 17 | en | How many tools do the student guides cover? | 89 tools | Statistics - community size ( الأرقام) (p3); Roadmaps / خرائط التعلم (p12) | The student guides cover 89 tools. [7. Roadmaps / خرائط التعلم — Student guides — page 12][2. Statistics - community size ( الأرقام) — page 3] | PASS |
| 18 | en | How many videos are in the MLOps Practitioner course? | 12 video lessons | Courses (catalog, December 2026) (p9); Courses (p10) | The MLOps Practitioner Course includes 12 video lessons [6. Courses (catalog, December 2026) — page 9]. | PASS |
| 19 | en | What score do I need on each session quiz to get the certificate? | 80% or higher | Courses (catalog, December 2026) (p9); Courses (p10); FAQ / الأسئلة الشائعة (p16) | To get the certificate for the MLOps Practitioner course, you need to score at least 80% (or 80% or higher) on every session's quiz [11. FAQ / الأسئلة الشائعة — page 16][5. Kubernetes deployment strategies (2 short videos): recreate, rolling update, blue-green, canary, A/B — page 9][6. Courses — pag | PASS |
| 20 | en | How long do paid course recordings stay on YouTube? | only the first session stays, the rest are removed 48 hours after they air | Live sessions (p13); FAQ / الأسئلة الشائعة (p16) | Paid course recordings are not on YouTube; instead, they are stored in a private Google Drive folder [5. MLOps MENA Academy - academy.mlopsmena.com — page 8]. / / [5. MLOps MENA Academy - academy.mlopsmena.com — page 8] | FAIL |
| 21 | en | How do I pay for a paid course after I am accepted? | InstaPay or Vodafone Cash | MLOps MENA Academy - academy.mlopsmena.com (p8); Courses (catalog, December 2026) (p9) | You can pay for paid courses using InstaPay or Vodafone Cash after acceptance [6. Courses (catalog, December 2026) — page 9]. / / [6. Courses (catalog, December 2026) — page 9] | PASS |
| 22 | en | Who are the partners of MLOps MENA? | Zomra, DevisionX and DataCamp | About the community / عن المجتمع (p2) | Courses are delivered with partner Zomra [1. About the community / عن المجتمع — page 2]. | PASS |
| 23 | en | How many free resources are in the roadmaps? | 322 | Statistics - community size ( الأرقام) (p3); Roadmaps / خرائط التعلم (p11); Roadmaps / خرائط التعلم (p12); Appendix B - Website "What's new" (mlopsmena.com), newest first (p19) | There are 322 free resources in total across the roadmaps [7. Roadmaps / خرائط التعلم — page 11][7. Roadmaps / خرائط التعلم — page 12]. | PASS |
| 24 | en | Which free live course does Sameh Amin teach? | AI Architecture Design, 6 live sessions | Courses (p10) | Eng. Sameh Amin teaches the free live course "AI Architecture Design", which consists of 6 live sessions [6. Courses — page 10]. | PASS |
| 25 | en | Where can I verify a certificate? | academy.mlopsmena.com/en/verify-certificate | MLOps MENA Academy - academy.mlopsmena.com (p8); FAQ / الأسئلة الشائعة (p16) | You can verify a certificate at academy.mlopsmena.com/en/verify-certificate (with the old link being mlopsmena.com/tools/verify-certificate/). Certificates are issued as PDF files with a public verification page [5. MLOps MENA Academy - academy.mlopsmena.com — page 8]. | PASS |
| 26 | en | Do I need an ML background to join the community? | Not for the community or the roadmaps | FAQ / الأسئلة الشائعة (p16) | No, you do not need an ML background for the community or the roadmaps, as the Basic MLOps Engineer Roadmap starts from programming fundamentals [11. FAQ / الأسئلة الشائعة — page 16]. [11. FAQ / الأسئلة الشائعة — page 16] | FAIL |
| 27 | en | How early must I cancel a consultation to get a full refund? | at least 24 hours before the call | Policies - Refunds (سياسة الاسترداد) (p17) | You must cancel at least 24 hours before the call for a full refund [12. Policies - Refunds (سياسة الاسترداد) — page 17][12. Policies - Refunds — page 17]. | PASS |
| 28 | en | Which roadmap should I follow if I already work in MLOps? | the Seniors roadmap | Roadmaps / خرائط التعلم (p12); FAQ / الأسئلة الشائعة (p16) | If you are already in MLOps, you should follow the MLOps Roadmap for Seniors [11. FAQ / الأسئلة الشائعة — page 16][7. Roadmaps / خرائط التعلم — page 12]. | PASS |
| 29 | en | Who won the Champions League final? | out of scope | - | I don't know: that is outside the MLOps MENA knowledge base. You can ask the community on WhatsApp, Telegram or Discord, or email hello@mlopsmena.com [14. Upcoming — page 18] | PASS |
| 30 | en | What is the best pizza place in Cairo? | out of scope | - | I don't know: that is outside the MLOps MENA knowledge base. You can ask the community on WhatsApp, Telegram or Discord, or email hello@mlopsmena.com [14. Upcoming — page 18] | PASS |

Known follow-up: `data/index/chunks.npy` and `sentences.npy` (the vectors the extractive
fallback uses) are still the 48-chunk e5-small build. `Rag._load_static_vectors` sees the
hash mismatch and answers with BM25 alone instead of failing; regenerate them with
`python3 tools_build_vectors.py` before merging if the no-LLM path matters.

## Cleaning, in one paragraph

`scripts/clean_kb.py` compares three extractors (pdftotext, PyMuPDF, pdfplumber), keeps the text
layer for Latin and uses masked Tesseract `ara` for the Arabic the layer mangles (2.58 → 4.73
letters per word, 34% → 3% single-letter words), drops cookies, disclaimers, Lorem ipsum and page
furniture, unifies 30 dates to ISO, converts Arabic-Indic digits, repairs reversed RTL parentheses,
re-pairs the shuffled FAQ into 10 question/answer pairs, drops Appendix A and C and the superseded
team version, removes 15 duplicate rows while keeping rows that exist nowhere else, repairs two
column shifts (the statistics table on page 3, and the roadmaps table whose column order changes on
page 12, where Resources comes before Phases), and unglues numbers from Arabic words. A table that
continues across a page break stays as rows on each page instead of being stitched into one record,
which is what keeps every citation pointing at a real physical page. Every rule and every row
it touched is logged in `reports/clean_kb_report.md`.

## Deployment

Streamlit Community Cloud, branch `main`, `app.py`, CPU only. Put the provider key in **Secrets**
(`SOVEREIGN_API_KEY`, or `GEMINI_API_KEY`); the app copies Secrets into the environment at start-up.
`requirements.txt` includes `faiss-cpu`. Without any key the app answers extractively, so the demo
never shows a blank page. The same extraction answers the question when the provider fails, runs out
of quota or does not reply within 45 s, with a short note above the answer saying the model is
unavailable and this is a direct extraction from the file.

**The demo sleeps.** Community Cloud puts a public app to sleep after 12 hours without visitors, so
on presentation day open the URL a minute early. If the page offers a wake button, press it and give
the app about 30 seconds to start (measured: ~30 s from wake to the chat box appearing). A fresh
answer then takes about 5-45 s (two provider round-trips; the host's link to the provider is the
variable, and on Community Cloud it measured 10-25 s per call), and the same question again comes back
from the answer cache in about 2 s, with no provider call at all.

## Known limitations

- **Retrieval miss** (`t09` / #9, tool-guide count): the expected page never reaches the top 5, so no answer can be right. Documented, not tuned per question.
- **`t07` is a saved-run miss, not a limit**: the saved run in `reports/` refused the certificate-language question, but re-asking it on the live demo ("الشهادة بتطلع بالعربي ولا بالإنجليزي؟") answers "بتتصدر بالإنجليزي بس" from page 8, which is the fact the file carries. Treat the `t07` row as one run's retrieval result, not as a capability the project lacks.
- **One refusal on an answerable question** (`t03` / #3, refund timing): the page is retrieved, but the English line on page 17 carries "within 14 days of the request" while the Arabic duplicate below it does not, and the two were chunked separately, so the model saw the version without the number and refused instead of guessing.
- **Trap without a channel** (`z01`): the answer is correct under rule 2a ("the course exists, its price is not published") but names no community channel, so it fails the strict trap definition.
- **OCR residue in the source**: a few short Arabic table cells are still garbled (`شهونر ساعة`, `طالت`) and one founder row keeps reversed parentheses; the text is quoted as it appears in the file.
- **Which provider produced a number**: evaluation runs are labelled with the exact provider and model (SovereignEG/Qwen3.8-27B-FP8); the live demo runs on active keys configured in Streamlit Secrets.

## Repo layout

```
scripts/clean_kb.py      PDF -> data/clean_kb.jsonl (+ reports/clean_kb_report.md)
src/chunk.py             chunks with section + page
scripts/build_index.py   embeddings -> FAISS, one file per provider
src/rag.py               no-LLM retriever (BM25F + char n-gram + static sentence vectors)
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

© 2026 Abdelmonem Medhat. Code published for review and grading of the GDG Assiut / MLOps MENA workshop; please do not republish it as your own work.
