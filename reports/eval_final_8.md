# The 8 unseen questions, run once on the final setting

2026-12-20, branch `eval-fixes`. `eval/questions_final.jsonl` was written and hashed
before any experiment (`2327cbe`, sha256 re-verified in `97efc73`,
`891c8ef4bcfa450ef473e267303bcc0eb55919d439205f247312f3b0a4219659`) and never run
until now. This is that run, on the final setting: the deployed extractive path
(`Rag(use_dense=False, use_static_vectors=True)`, static vectors, no LLM, no key),
after the line-break fix, with the sentence weight discarded.

**Result: 3 of 8 pass.**

| # | question | expected | page | result | what it answered |
|---|---|---|---|---|---|
| n01 | بعد ما أدفع، بياخدوا قد إيه عشان يتأكدوا من الدفع؟ | payment is usually verified within 1-2 business days | 8 | FAIL | )2 بعد القبول ادفع ب InstaPay أو /  / المصدر: 5. MLOps MENA Academy - academy.mlopsmena.co |
| n02 | امتى لازم ألغي الاستشارة عشان الفلوس ترجع كلها؟ | cancel at least 24 hours before the call for a full refund | - | FAIL | معرفش. البيانات اللي عندي عن MLOps MENA بس، والسؤال ده برّه نطاقها. / تقدر تسأل المجتمع نف |
| n03 | قناة اليوتيوب عندها كام مشترك؟ | 3520 subscribers | 14 | FAIL | المشتركين حوالى 35 ألف, وعدد الفيديوهات 108 /  / المصدر: 9. YouTube channel - MLOps MENA C |
| n04 | How many followers does the LinkedIn page have now? | 7388 followers, the live page figure | 3 | PASS | \| LinkedIn followers (live page) \| 7388 \| linkedin.com/company/mlops-mena, 2026-12-09 \| ne |
| n05 | عندهم كام student guide للـ tools؟ | guides for 89 tools | 12 | FAIL | الإجابة موجودة في المصدر بالإنجليزي فقط. / 2026-10-2026 alone added 80 student guides /  / |
| n06 | مين قائدة فريق البحث؟ | Khadija Ahaidous, AI Research Lead | 5 | PASS | قائد فريق المحتوى: زكريا أحمد. قائدة فريق البحث: خديجة أحيدوس. /  / المصدر: 3. Team & lead |
| n07 | What languages are the courses taught in? | Arabic and English | - | FAIL | I don't know. My data only covers MLOps MENA, and this question is outside it. / Ask the c |
| n08 | مين كسب كأس العالم 2026؟ | out of scope | - | PASS | معرفش. البيانات اللي عندي عن MLOps MENA بس، والسؤال ده برّه نطاقها. / تقدر تسأل المجتمع نف |

## What the 5 failures are

`n01` - بعد ما أدفع، بياخدوا قد إيه عشان يتأكدوا من الدفع؟ (1-2 business days).
Cited page 8, the right page, and quoted the wrong sentence from it (the InstaPay
line instead of the verification-time line). A ranking miss inside the right page.

`n02` - امتى لازم ألغي الاستشارة عشان الفلوس ترجع كلها؟ (cancel 24 hours before the
call for a full refund, page 17). **Refused as out of scope.** The refusal gate
reads the colloquial question as unknown vocabulary; the answer is in the corpus.

`n03` - قناة اليوتيوب عندها كام مشترك؟ (3520, page 14). The corpus states it twice
in one line: `Subscribers: 3520 (≈3520) · Videos: 108 · checked 2026-12-09.` in
English, then `المشتركين حوالى 35 ألف` in Arabic. The answer quoted the Arabic half,
so the page is right and the sentence carrying 3520 lost the ranking. Two spellings
of the same figure in one line, and the extractive path can only quote one.

`n05` - عندهم كام student guide للـ tools؟ (89). Answered `80 student guides`,
the 2026-only count on the same page instead of the total. A ranking miss between
two numbers on one page.

`n07` - What languages are the courses taught in? (Arabic and English). **Refused
as out of scope.** In scope, and the corpus states it.

## What it says about the file

Two of the five failures are the refusal gate firing on in-scope questions, which
the 30 and the 10 barely exercise (1 of 40): `n02` and `n07`. The other three are
the same ranking miss the 30 and the 10 already show - the right page is found and
the wrong sentence inside it is quoted (`n01`, `n03`, `n05`). None of the five is a
missing fact: every expected answer is in the corpus, on a page the system cites or
should have cited.
