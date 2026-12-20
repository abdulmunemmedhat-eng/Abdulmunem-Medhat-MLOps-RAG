# The grader was fixed, and every setting was measured again — 20 December 2026

The grader in `eval/` decided whether a run counted, and it was too generous in
three ways. It is fixed in `eval/grade_rules.py` (one module, called by
`eval/run_set.py`, `eval/run_static.py` and `eval/run_variants.py`), and every
setting was measured again on the 30-question set and the held-out 10.

The short version: the substring cheat only ever bought **one** question (t06,
in the two-sentence setting). The length rule is what moves the ranking. The
two-sentence setting went from 25/30 to **4 full passes of 30**, because 19 of
its 23 remaining passes are more than twice the reference length.

## What the grader got wrong

1. **A keyword was a substring of the answer with every space removed.**
   `norm("12") in norm(answer)` is true for `"2026-12-09"`. That is how t06
   ("كورس MLOps Practitioner فيه كام فيديو؟", expected *12 video lessons*)
   passed in the two-sentence setting: the answer never says twelve, it says
   "checked 2026-12-09".
2. **The page and the fact were checked independently.** A right word anywhere
   in the answer plus a right page anywhere in the answer was a pass, so a
   second sentence borrowed from another page could carry the pass.
3. **The length was never recorded.** A setting that passes more questions by
   saying more scored like one that answers better.

## What the grader requires now

1. **Word boundaries.** A numeric keyword matches only when no digit or letter
   touches it, and a single number is refused when it sits inside a longer
   numeric token that is a date (`12` in `2026-12-09`, `12` in `2026-12`).
   A range keyword (`6-9`, `12-13`) still matches `6 لـ 9`, `6 to 9`, and
   `2026-12-13`. Arabic is folded first — hamza/alef, ya, ta marbuta — and
   Arabic-Indic digits are written in Western form, so `١٢` and `12` are the
   same token, and both sides are matched on word boundaries.
2. **The page and the fact in the same sentence.** The extractive path now
   returns `evidence_pages` (the page each quoted sentence came from, in order),
   and the keyword has to come from a sentence whose own page is expected. The
   cited page still has to be expected too.
3. **Length.** `answer_chars` and `evidence_chars` are recorded with every row.
   An answer whose quoted sentences are longer than twice its reference length
   is flagged **too long** and is not a full pass. The note and the citation
   line are excluded from that count: they are the same forty-odd characters in
   every answer and are not something a setting pads.

`pytest` covers the grader itself in `tests/test_grade_rules.py` (20 tests):
the `2026-12-09` case, the over-long case, the short correct case, the Arabic
hamza/ta-marbuta case, the Arabic-Indic digits, the wrong-sentence-page case,
the wrong cited page, ranges, refusals and synonyms.

## Judgment calls, so they can be argued with

* **The reference length is the corpus sentence, not `expect`.** The question
  files' `expect` field is a three-to-five word fact ("5000 EGP", "12 video
  lessons"), so twice its length is shorter than a single sentence and would
  flag **every** answer ever written. The reference used is the median length
  of the sentences that sit on an expected page and carry the expected keyword:
  the answer as the document states it. The `expect` reading is still recorded
  per row (`too_long_expect`) for anyone who wants it.
* **An English keyword matches its inflected form** ("senior" matches "the
  Seniors roadmap", "paywall" matches "paywalled"). Without that, u13 and x08
  would fail for the wrong reason — the fact is there, the word is just
  plural. Arabic stays strict: an Arabic suffix can change the word.
* **A number glued to a letter is not a standalone number**, which is the rule
  as asked for. It costs t04 in the two-sentence setting, where the PDF glues
  the word to the price ("السعر5000 جنيك"). Under a digits-only reading of the
  same rule, t04 comes back and the two-sentence setting reads 24 pass / 5 full.

## The table

`full` = pass and not over twice the reference length. `too long` counts
passing answers that were flagged, not every flagged row.

| setting | 30: pass | 30: full | 30: too long | 10: pass | 10: full | 10: too long | mean answer chars (30 / 10) | mean reference chars (30 / 10) |
|---|---|---|---|---|---|---|---|---|
| base (one sentence, no filter) | 19 | 19 | 0 | 7 | 7 | 0 | 141 / 133 | 60 / 51 |
| filter (the deployed path) | 21 | 21 | 0 | 7 | 7 | 0 | 146 / 134 | 60 / 51 |
| expand (one sentence + neighbours) | 21 | 16 | 5 | 7 | 5 | 2 | 175 / 161 | 60 / 51 |
| filter + expand | 22 | 16 | 6 | 7 | 5 | 2 | 180 / 167 | 60 / 51 |
| two (two sentences, each with neighbours) | 23 | 4 | 19 | 7 | 2 | 5 | 277 / 273 | 60 / 51 |
| doc2query | 21 | 21 | 0 | 7 | 7 | 0 | 146 / 134 | 60 / 51 |

Controls, for reading the filter and the span apart:

| setting | 30: pass | 30: full | 30: too long | 10: pass | 10: full | 10: too long | mean answer chars (30 / 10) |
|---|---|---|---|---|---|---|---|
| two, no filter | 23 | 4 | 19 | 7 | 2 | 5 | 278 / 273 |
| doc2query, no filter | 20 | 20 | 0 | 7 | 7 | 0 | 142 / 133 |

## Old grader vs new, same answers

| setting | 30: old → new | 10: old → new | what changed |
|---|---|---|---|
| base | 19 → 19 | 7 → 7 | nothing: no answer quotes a date by accident and none is padded |
| filter | 21 → 21 | 7 → 7 | nothing |
| expand | 21 → 21 | 7 → 7 | same passes; 5 of them are over twice the reference length |
| filter + expand | 22 → 22 | 7 → 7 | same passes; 6 of them are too long |
| two | 25 → 23 | 7 → 7 | t06 lost (its "12" was the month of a date), t04 lost (the PDF glues the price to the word: "السعر5000") — and 19 of the 23 left are too long |
| doc2query | 21 → 21 | 7 → 7 | nothing |

So the grader change costs the two-sentence setting two questions and the
length rule costs it nineteen more. Everything else is unchanged, and that is
the honest reading: the old numbers were not inflated, they were just
unchecked.

## What the numbers say

* **The filter is worth +2 on the 30 (19 → 21) and costs nothing in length**
  (141 → 146 mean characters) and nothing on the 10 (7/7). It is the only change
  here that pays.
* **The two-sentence setting was mostly padding.** +4 passes over base became
  +4 passes with 19 of them more than twice the reference length. Its mean
  answer is 277 characters against a 60-character reference. On the 10 it is
  worse than base once length is counted (2 full against 7).
* **doc2query is neutral**: 21/30 and 7/10, the same answers at the same
  length.
* **The 30/10 gap is unchanged and still the real problem**: every setting gains
  on the 30 and nothing moves on the 10. The two-sentence setting is the
  clearest overfit: 25/30 against 7/10, and 4 full against 2.

## The gate

`make verify` is still **red**: the deployed extractive path passes **21/30**
against a bar of 22. The bar was left at 22 — this run does not move it.

```
21/30 passed | 21 full (not over twice the reference length) | 1 flagged too long
FAIL: 21/30 is below the 22/30 bar
```

## pytest

```
$ python3 -m pytest -q
............................ss.......................................        [100%]
67 passed, 2 skipped in 1.03s
```

The two skips are the FAISS-backed index tests: faiss is not installed in this environment.

## Reproduce

```
make verify                                     # tests, README stats, the gate
python3 eval/run_variants.py --controls          # the six settings + the two controls
```

Per-question tables: `reports/variants_graderfix_<setting>_<set>.csv`.
The raw numbers: `reports/variants_graderfix.json`.
