# The seven-feature sentence weight: trained, measured, discarded

2026-12-20, branch `eval-fixes`, the last experiment on this file. The acceptance
rule was rewritten and committed on its own before this run (`97efc73`,
`reports/acceptance_rule.md`): wins on the held-out 821, the 30 does not fall
below 21 with the filter alone, the mean answer length stays under 146 chars, and
every question that drops is printed with its reason.

## What was added

The five features of the previous attempt, and exactly two more:

| feature | what it is |
|---|---|
| `qcov` | share of the question's content words that the sentence carries. A ratio, not a count: interrogatives, function words and Egyptian fillers are already gone from the question (that is what `analyze` keeps), and both sides are compared in the folded form the grader matches in. A long sentence holding three of the question's words and a short one holding one are scored 3/n and 1/n, so a longer answer cannot win by repeating more words - the failure the two-sentence answer set was measuring. |
| `hpos` | where the sentence sits under the heading of its own section: 1.0 for the sentence the heading introduces, falling to 0.0 for the last one in the section. The heading is **not** pasted onto the sentence text; only distance is measured. A section whose heading is repeated inside every one of its own sentences carries no positional signal, so the whole section is held at the neutral midpoint 0.5. |

`hpos` never needed its neutral rule on this corpus: no section repeats its
heading in every sentence (0 of 61 chunks), so every candidate got a real
position. The 29 sentences sitting at exactly 0.5 are the middle sentence of a
three-sentence section, not neutrals.

Nothing else changed: the junk filter, the refusal decision, the answer text and
the citation are the deployed ones. Sentence length is still not a feature.

## Trained on the same split

`data/index/doc2query.jsonl`, 821 generated questions, split by page exactly as
before - train pages 3, 4, 7, 10, 15, 16, 17, 18, 19 (412 questions, 362 usable),
held out pages 1, 2, 5, 8, 9, 11, 12, 13, 14 (409 questions, 335 usable). 355 of
421 sentences are candidates after the junk filter and the front matter.

| feature | coefficient (standardised) |
|---|---|
| bm25 | +0.840 |
| sim | -0.427 |
| num | +0.037 |
| name | -0.354 |
| row | +0.107 |
| qcov | +0.228 |
| hpos | +0.018 |
| intercept | -1.730 |

The two new features carry almost no weight: `qcov` +0.23 and `hpos` +0.02
against `bm25` +0.84. Both are collinear with what BM25 already measures (a
sentence that carries the question's words is a sentence BM25 already scores
high), and `hpos` barely separates anything: the fact that answers a question
sits anywhere in its section.

## Held out, per question type

Top-1 = the sentence quoted as the answer is the sentence the question was
written for.

| type | n | deployed top-1 | weighted top-1 | gain | deployed top-3 | weighted top-3 |
|---|---|---|---|---|---|---|
| quantity | 48 | 22 | 32 | +10 | 28 | 35 |
| person | 41 | 21 | 25 | +4 | 30 | 32 |
| place | 21 | 8 | 9 | +1 | 11 | 12 |
| time | 19 | 10 | 9 | -1 | 14 | 14 |
| language | 2 | 1 | 2 | +1 | 2 | 2 |
| general | 204 | 73 | 78 | +5 | 113 | 119 |
| **total** | **335** | **135 (40.3%)** | **155 (46.3%)** | **+20** | **198** | **214** |

The five-feature weight scored 152 here; the two new features are worth +3 of
that +20, and most of the +3 is `person` (+4), not `quantity` where the bridging
was expected to pay.

## The 30 and the 10

Same extractive path as the app, same grader, same reference pool. The only
difference between the two columns is `Rag(sentence_weight=...)`.

| set | setting | pass | full | too long | mean answer chars |
|---|---|---|---|---|---|
| 30 | filter (deployed) | **21/30** | 21 | 1 | 145.7 |
| 30 | + seven-feature weight | **16/30** | 16 | 0 | 130.2 |
| 10 | filter (deployed) | **7/10** | 7 | 0 | 134.0 |
| 10 | + seven-feature weight | **4/10** | 4 | 1 | 124.2 |

### Every question that dropped, and why

`t02` الكتاب اللي بيقروه مين كاتبه؟ (expected "Chip Huyen", pages 7/15) - was
page 15, *The MLOps MENA Book Club reads "Designing Machine Learning Systems"*;
now page 14, a YouTube row *Book Club 0 - How to read a technical book - 1124
views*. The weighted score read the row's shared words as the topic.

`t03` الفلوس بترجع على نفس وسيلة الدفع في كام يوم؟ (expected 14 days, page 17) -
was the refund sentence on page 17; now page 8, *الفريق بيراجع الدفع عادة خلال
1-2 يوم عمل*, which carries a number and the payment words but answers a
different question.

`t10` رودماب Basic MLOps Engineer بياخد قد ايه؟ (expected 6-9 months, pages
11/12) - was the roadmap row with 6-9 months on page 12; now page 16, a
paragraph about where the roadmap starts. The paragraph repeats more of the
question's words; the row carries the answer.

`t11` لو أنا شغال DevOps وعايز أدخل MLOps أبدأ منين؟ (expected the DevOps to
MLOps Transition roadmap, pages 12/16) - was the roadmap sentence on page 12;
now page 11, a mangled table row *| DevOps to MLOps Transition | DevOps → MLOps |
شهونر ساعة | 5 | 31 |* that mentions the roadmap but does not answer.

`t13` المجتمع بيقدم للشركات خدمات ايه؟ (expected talent outsourcing, training,
project delivery, consultation, page 18) - was page 18; now page 2, *Paid
company services (training, staffing,* - the same list cut off at the top of
the page, and cut by the PDF line break (the `x09` bug).

`u01` What is the tagline of the MLOps MENA Academy? (expected the tagline, page
8) - was the tagline itself; now another sentence from the same page that
repeats "MLOps MENA Academy" instead of carrying the tagline.

`u03` How many videos are in the MLOps Practitioner course? (expected 12 video
lessons, pages 9/10) - was the sentence with "12 lessons"; now a table row
*| The MLOps Practitioner Course | n/a* on page 14, which carries the course
name and no number.

`u04` What score do I need on each session quiz to get the certificate?
(expected 80%, pages 9/10/16) - was the sentence with "80 %"; now a fragment
*on each session's quiz → Certificate of Attendance issued automatically* on
page 9, which shares every content word and drops the number.

On the 10: `x04` (54 enrolled) moved from the sentence carrying 54 to a table
row with the course name; `x06` (Eng. Sameh Amin) moved to a table header;
`x07` (capstone due date) moved from the deadline to *Final project: a RAG
assistant*; `x08` (never paywalled) moved from the sentence that says "never
paywalled" to one that says "free" - the yes/no answer lost its word.

Gained: `u02` (89 tools), `u06` (InstaPay / Vodafone Cash), `u07` (partner
Zomra), and `x09`, which now passes by quoting *paid content outside the
course.* - a fragment the PDF's line break cut out of a longer sentence. That
pass is the truncation bug scoring a point, not the weight finding the answer.

## The decision: discarded again

| condition | measured | verdict |
|---|---|---|
| wins on the held-out 821 it was not trained on | 155/335 vs 135/335, +20 | met |
| the 30 does not fall below 21 | 16/30 | **not met** |
| mean answer length under 146 chars | 130.2 vs 145.7 | met |

The rule fails on the second condition. The weight is **discarded**, nothing is
activated, and the deployed path stays at 21/30 and 7/10.

Why the two features did not buy what they were meant to buy. Coverage and
section position were named as the signals that bridge a colloquial question to
an English sentence. They are not that bridge here:

* **Coverage is what BM25 already has.** A sentence that carries the question's
  words is a sentence BM25 already ranks high, so the fitted coefficient stays
  small and the feature mostly re-states `bm25`. What it does add, it adds in
  the wrong direction: the sentence that repeats the topic words beats the
  sentence that carries the fact (t10, u01, u03, u04), because the fact sentence
  is often a short row or a table line with none of the question's words.
* **Position under a heading is nearly constant.** A section has three or four
  sentences; the answer is not reliably the first one. On the generated
  questions the feature earns +0.02, and on the 30 it moves nothing.
* **The training set cannot teach the bridging.** The generated questions are
  written *from* an English sentence, so their words are the sentence's words.
  A colloquial question and a sentence that share no word (t02: "الكتاب اللي
  بيقروه" against "Designing Machine Learning Systems") never appear in
  training, so no coefficient learned there can prefer the second. The
  hand-tuned score handles those with the section-title terms and the
  answer-type rules, and neither is a feature this experiment allows.
* **The 30 needs the rules the weight throws away.** Answer-type matching
  ("the question asks for a number, so prefer the sentence with a number next to
  the word it counts"), the section-title coverage, the boilerplate and
  stale-page penalties. Replacing the whole score with a seven-term linear model
  drops all of them, and the 8 drops are exactly where one of them was doing the
  work.

Two experiments on this file, both measured against a rule written before the
run, both discarded. The extractive path stays at **21/30** and **7/10**.
