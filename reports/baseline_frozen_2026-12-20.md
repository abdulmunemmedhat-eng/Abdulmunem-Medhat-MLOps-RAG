# The frozen baseline, final grader — 2026-12-20

One grader, one length constant, six settings, both sets. This file is written by
`python3 eval/run_variants.py --out reports/baseline_frozen.json --write-readme`;
the table is the same one the README carries, and the raw rows are in
`reports/baseline_frozen.json` and `reports/baseline_frozen_<setting>_<set>.csv`.

**These numbers are a measurement fix, not a system improvement.** The retrieval and
ranking code did not change: the same answers are graded by different rules, and the
`old grader` column shows what those same answers score under the rule this one
replaced. The word and sentence rules got stricter; the number rule stopped refusing
a price the PDF glues to its word. A setting that reads higher than in the previous
table moved because of that second change, not because retrieval or ranking got
better.

## What the grader requires now

1. **A whole word.** A keyword has to stand on its own. An English keyword matches
   from the start of the word with at most a two-letter tail (`\bsenior\w{0,2}\b`),
   so "senior" matches "seniors" and does not match inside "seniority". A number
   matches when no digit, dash, colon or slash touches it — those make it part of a
   date, a time or a range — while a letter touching it is fine, so "السعر5000" is
   5000 and "12" inside "2026-12-09" is not twelve.
2. **The fact and the page in the same sentence.** The keyword must come from a
   sentence whose own page is an expected page, and the cited page must be expected
   too.
3. **Length, as one constant.** `LENGTH_FACTOR = 3.0` in
   `eval/grade_rules.py`, read through `length_limit`, so the threshold has a single
   definition. An answer whose quoted sentences exceed it is flagged `too_long`.

## The table

`pass` = the fact in a sentence on an expected page, with an expected citation.
`full` = `pass` and the quoted sentences within the length limit. `too long` counts
passing answers that were flagged, not every flagged row.

| setting | 30: pass | 30: full | 30: too long | 30: mean chars | 10: pass | 10: full | 10: too long | 10: mean chars | old grader 30 | old grader 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 20 | 20 | 0 | 157.0 | 7 | 7 | 0 | 141.7 | 20 | 7 |
| filter | 22 | 22 | 0 | 165.0 | 7 | 7 | 0 | 151 | 22 | 7 |
| expand | 22 | 22 | 0 | 211.2 | 7 | 7 | 0 | 160.9 | 22 | 7 |
| filter+expand | 23 | 22 | 1 | 216.2 | 7 | 7 | 0 | 170.2 | 23 | 7 |
| two | 25 | 12 | 13 | 315.3 | 7 | 4 | 3 | 276.5 | 26 | 7 |
| doc2query | 21 | 21 | 0 | 163.7 | 7 | 7 | 0 | 151 | 21 | 7 |

**Length sensitivity** — the same answers re-graded at each factor, `full` passes on the 30-question set (the mean reference answer is 69.8 characters, so 3x is about 209):

- **2.5x** — base 19, filter 21, expand 19, filter+expand 19, two 10, doc2query 20
- **3x** — base 20, filter 22, expand 22, filter+expand 22, two 12, doc2query 21
- **4x** — base 20, filter 22, expand 22, filter+expand 22, two 18, doc2query 21

**The order flips with the factor** (position at 2.5/3/4x: filter 1/3/3, expand 4/2/2, filter+expand 3/1/1, doc2query 2/4/4). The length of an answer is therefore a recorded column only — `too_long` and `length_limit` are in every row of every CSV — and it does not enter the success count: `pass` is the success column, and the ordering to read is by `pass`.

`pass` does not move with the factor in any setting on either set, which is the measured form of the same statement: the length rule gates `full` and nothing else.

## Against the previous table

`reports/variants_graderfix.json` was graded with the hard-coded 2x rule and the
older word and number rules. Same answers, two rules:

| setting | 30: pass | 30: full | 10: pass | 10: full |
|---|---|---|---|---|
| base | 19 -> 20 | 19 -> 20 | 7 -> 7 | 7 -> 7 |
| filter | 21 -> 22 | 21 -> 22 | 7 -> 7 | 7 -> 7 |
| expand | 21 -> 22 | 16 -> 22 | 7 -> 7 | 5 -> 7 |
| filter+expand | 22 -> 23 | 16 -> 22 | 7 -> 7 | 5 -> 7 |
| two | 23 -> 25 | 4 -> 12 | 7 -> 7 | 2 -> 4 |
| doc2query | 21 -> 21 | 21 -> 21 | 7 -> 7 | 7 -> 7 |

Order by `pass` on the 30-question set — before: two, filter+expand, doc2query, expand, filter, base; after: two, filter+expand, expand, filter, doc2query, base.
Settings whose position moved: doc2query, base.
Pass counts that moved: base on the 30-question set 19 -> 20; filter on the 30-question set 21 -> 22; expand on the 30-question set 21 -> 22; filter+expand on the 30-question set 22 -> 23; two on the 30-question set 23 -> 25. Each move is a row the rule stopped refusing; the per-question CSVs carry the `why` for every row, and no retrieval or ranking code changed.

