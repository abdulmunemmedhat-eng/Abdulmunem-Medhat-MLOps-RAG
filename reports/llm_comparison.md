# Five questions, extractive vs LLM (SovereignEG)

Run 13 Dec 2026 22:24 EET. Model: `SovereignEG/Qwen3.8-27B-FP8` (the default in
`src/llm.py`). Same retrieval, same chunks, same citation rule.

| # | question | extractive answer | LLM answer | cited page | verdict |
|---|---|---|---|---|---|
| 1 | مين اللي بيقدم نادي الكتاب؟ (EG) | "قبل وأثناء وبعد القراءة \| 10/11/2026" - an episode title, not the presenter | "المقدم بتاع نادي الكتاب هو م. أحمد عبدالعال." | 15 (Book Club) | extractive wrong, LLM right |
| 2 | الورشة هتكون فين؟ (EG) | "ورشة أسيوط يوم 10 ديسمبر فى جامعة بدر بأسيوط." | "الورشة هتكون في جامعة بدر بأسيوط، يوم 10 ديسمبر 2026." | 18 (Upcoming) | both right |
| 3 | أقدر أدفع إزاي؟ (EG) | "بعد القبول ادفع بـ InstaPay أو Vodafone Cash ... وارفع إثبات الدفع." | same facts, plus "الفريق بيراجع الدفع عادةً خلال 1-2 يوم عمل" | 8 (Academy) | both right, LLM fuller |
| 4 | كم عدد المشتركين في قناة اليوتيوب؟ (MSA) | "المشتركين حوالى 35 ألف ... الفيديوهات.108" - 3.5k read as 35k | "عدد المشتركين في قناة اليوتيوب حوالي 3520 مشترك." | 3 (Statistics) | extractive wrong, LLM right |
| 5 | بكام تذكرة القطار من القاهرة لأسيوط؟ (out of scope) | not refused; answered with the workshop line from page 18 | refused: "معرفش ..." + community channels | - | extractive wrong, LLM right |

Score: extractive 2/5 (one partial), LLM 5/5.

Citation check: every cited page was re-extracted from the PDF and compared with the
answer. All four citations point at the right page and the right section. For the LLM the
wording is the model's own, so a verbatim match is the wrong test; the check used the
answer's key terms (names, numbers, Latin terms) and they are on the cited page - for #4
the number 3520 is in the statistics table on page 3.

Tokens reported by the API, per call: prompt 1,200 / 1,203 / 1,118 / 970 / 923;
completion 142 / 211 / 223 / 164 / 145 (reasoning tokens included). Total 6,299 tokens
for the five questions, about 1,260 per question.

The key was read from the vault into a 0600 file, used for this run, and deleted
afterwards; it was never printed.
