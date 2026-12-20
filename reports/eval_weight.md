# The five-feature sentence weight: trained, measured, discarded

2026-12-20, branch `eval-fixes`. The acceptance rule was committed before the
experiment, on its own (`reports/acceptance_rule.md`, commit `f3f5a92`), and it
is quoted in full under "The decision" below. The 8 unseen questions
(`eval/questions_final.jsonl`, sha256 in `eval/questions_final.sha256`, commit
`2327cbe`) were written and hashed before any run and were never run, because
the rule failed.

## What was trained

`data/index/doc2query.jsonl` holds 821 questions written offline for one
sentence each (`sent_idx` + `chunk_id`), so every question carries its own gold
sentence. The split is by page, not at random: two questions written for
sentences on the same page stay on the same side, so the held-out half cannot be
answered by a neighbour the model has already seen.

| side | pages | questions | usable |
|---|---|---|---|
| train | 3, 4, 7, 10, 15, 16, 17, 18, 19 | 412 | 362 |
| held out | 1, 2, 5, 8, 9, 11, 12, 13, 14 | 409 | 335 |

"Usable" drops the questions whose gold sentence the deployed path cannot quote
at all (front matter, or a line the junk filter drops): 50 in train, 74 in the
held-out half. They are left out of the measurement instead of being scored as
failures.

Five features, and nothing else: sentence BM25, embedding similarity (the
committed e5-small sentence vectors, query vector as the IDF-weighted mean of
the sentences that carry the question's terms - no encoder, no API), "carries a
digit", "carries a proper name", "is a table row". Sentence length is not a
feature. The model is a logistic regression fitted with Newton-Raphson on five
columns (`scripts/train_sentence_weight.py`), class weighted because one
candidate in 355 is the gold sentence.

| feature | coefficient (standardised) |
|---|---|
| bm25 | +1.064 |
| sim | -0.424 |
| num | +0.066 |
| name | -0.336 |
| row | +0.064 |
| intercept | -1.706 |

The negative `sim` is collinearity, not a finding: sentence BM25 and the query
vector are built from the same terms, so once BM25 is in the fit the residual
direction of `sim` points the other way. The five coefficients only mean
anything together, which is why the file carries the standardisation constants
next to them.

## Held out, per question type

One rule table on the interrogative words, applied identically to the generated
questions and to the two hand-written sets: كام / بكم (quantity), مين / who
(person), فين / where (place), امتى / when (time), أي لغة / which language
(language), everything else general.

Top-1 = the sentence quoted as the answer is the sentence the question was
written for. Measured on the 335 usable held-out questions.

| type | n | deployed top-1 | weighted top-1 | gain | deployed top-3 | weighted top-3 |
|---|---|---|---|---|---|---|
| quantity | 48 | 22 | 32 | +10 | 28 | 35 |
| person | 41 | 21 | 21 | 0 | 30 | 29 |
| place | 21 | 8 | 10 | +2 | 11 | 12 |
| time | 19 | 10 | 8 | -2 | 14 | 14 |
| language | 2 | 1 | 2 | +1 | 2 | 2 |
| general | 204 | 73 | 79 | +6 | 113 | 117 |
| **total** | **335** | **135 (40.3%)** | **152 (45.4%)** | **+17** | **198** | **209** |

On questions generated from the corpus the weight does what it was trained to
do: it puts the right sentence first more often than the hand-tuned score, and
the gain sits in quantity questions (+10 of 48), which is what "carries a digit"
buys.

## The 30 and the 10

Same extractive path as the app (`Rag.answer(..., mode="extractive",
answer_span="sentence")`), same grader (`eval/grade_rules.py`), same corpus
sentence pool. The only difference between the two columns is
`Rag(sentence_weight=...)`. `mean answer` is the whole answer text, note and
citation line included - the number the acceptance rule names.

| set | setting | pass | full | too long | mean answer chars |
|---|---|---|---|---|---|
| 30 | filter (deployed) | 21/30 | 21 | 1 | 145.7 |
| 30 | + learned weight | 15/30 | 15 | 0 | 132.2 |
| 10 | filter (deployed) | 7/10 | 7 | 0 | 134.0 |
| 10 | + learned weight | 5/10 | 5 | 0 | 117.5 |

Per question, on the 30: dropped `t02 t03 t10 t11 t12 t13 u01 u03 u04`, gained
`u02 u06 u07`. On the 10: dropped `x04 x06 x07`, gained `x09`.

## The decision: discarded

The acceptance rule, as committed before the run:

> الوزن يتقبل لو كسب على الـ821 المحجوزة اللي ما اتدربش عليها، ومنزّلش أي سؤال ناجح في الـ30، ومزوّدش متوسط طول الرد عن 146 حرف (الفلتر لوحده). لو أي شرط فيهم فشل، يتشطب ومتعدّلش الأوزان تاني.

| condition | measured | verdict |
|---|---|---|
| wins on the held-out 821 it was not trained on | 152/335 vs 135/335, +17 | met |
| drops no question that passes in the 30 | 9 dropped (`t02 t03 t10 t11 t12 t13 u01 u03 u04`) | **not met** |
| mean answer length not above 146 chars | 132.2 vs 145.7 | met |

The rule fails on the second condition, so the weight is **discarded** and the
weights are not tuned again. Nothing is activated: the deployed path is
unchanged at 21/30 and 7/10, `Rag(sentence_weight=...)` stays a measurement
switch that ships no weight file, and the fitted file sits in
`reports/sentence_weights_discarded.json` for the record only.

Why it wins on the generated set and loses on the 30: a generated question is
written *from* the sentence, so it shares the sentence's wording and BM25 alone
can separate the candidates. The hand-written questions ask in Egyptian
colloquial, and the line that answers them often shares no word with the
question (كام واحد في المجتمع على الديسكورد؟ against a table row reading
| Discord members | 900+ |). Coverage, proximity and the section-title terms in
the hand-tuned score are exactly the signals that bridge that gap, and none of
them is one of the five allowed features. Ranking the generated set is a
different task from ranking the 30, and the rule asked for the second one.

## Why the three holdout failures fail (x01, x02, x09)

Checked against the deployed path with the junk filter on and off; the ranks are
positions in `score_sentences` output.

**x01 مين اللي أسّس المجتمع ده؟** - the answer lines are all in the pool and
none of them is junk: the team table row with آية سلامة ناصر / Founder (page 5),
المؤسسة: م. آية ناصر سلامة (page 5) and Aya Nasser Salama (Founder, ... (page 8).
They rank 58, 26, 37 and 39. The winner is the page-2 definition line "MLOps
MENA Community is a free MLOps and AI learning community for engineers across
the Middle East and North Africa" at 1.376, from a page that is not one of the
expected pages. **Ordering failure**: the right line is a candidate and loses to
a topically adjacent line on another page.

**x02 كام واحد في المجتمع على الديسكورد؟** - the gold line "around 900+ people
on Discord" is ranked **2** (0.990), and the table row for Discord members is
rank 69. The winner is the page-18 line "Capstone submission deadline: Sunday
2026-12-13 7:00 pm Cairo time" (1.201) - the same line that answers x07.
**Ordering failure**, one place off: the number-and-date bonus lifts a different
page's line over the answer.

**x09 What does the code of conduct say about sharing paid content?** - two
things at once. The code-of-conduct sentence is cut by the PDF's line break into
"Don't record, screenshot or share others' personal info without consent; don't
share session links or" (page 17, rank 346) and "paid content outside the
course." (page 17, rank 20), so **no single sentence carries the fact**; and the
winner is a page-7 fragment, a stray quote about a club lead (0.871), a line the
junk filter lets through. So x09 is **ordering plus segmentation**, while x01
and x02 are ordering only.

None of the three is the junk filter's fault: every gold line survives it. Two
of the three (x01, x02) are the same failure type - the answer sentence is in
the candidate list and ranks below a line from another page. x09 adds a fault
the ranking cannot fix, because the sentence it needs does not exist in one
piece.

## What this leaves

The weight is gone, and with it the idea that five surface features can replace
the hand-tuned ordering. What the measurement does leave behind is the honest
shape of the remaining gap: 2 of the 3 holdout failures are ordering between
lines from different pages, 1 needs the corpus's line breaks repaired before any
ranking can quote it, and the hand-written questions are answered by lines that
share no word with the question - which is where the next change has to look.
