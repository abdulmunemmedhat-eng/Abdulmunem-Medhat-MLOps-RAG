# x09: the PDF line break that cut a sentence in half

2026-12-20, branch `eval-fixes`. This is the fix the failure path asked for, as an
independent change, measured on its own before anything else touches it.

## The bug

The cleaned knowledge base keeps one PDF line per record, and the chunker joined
them back with newlines. The sentence splitter then read every line as a unit, so
a sentence the PDF broke across two lines became two candidates:

    ... don't share session links or
    paid content outside the course.

The first half is a cut-off fragment: it cannot be quoted as an answer, and when
it happens to carry the question's words it competes with the sentence that does
answer. That is x09 ("what does the code of conduct say about sharing paid
content?"), and it is also why the discarded seven-feature weight "passed" x09 by
quoting `paid content outside the course.` - a half line, scored as an answer.

## The rule

`src/chunk.py`: `glue_cut_lines` / `_cut_by_line_break`.

A line is joined to the line below it when

* the line does not end on punctuation, **and**
* neither line is a table row, a bullet, a numbered item, a Q/A line, or a
  heading-shaped line, **and**
* the line below continues it: it starts in lowercase, or the line ends on a
  joining word (the, of, or, not, مع, على, ...), or it ends on a single hyphen the
  PDF put there.

The rule has to be that narrow, because every list item, heading and table row in
this corpus also ends without a period. A wider version ("join any line that does
not end with punctuation") produced 107 joins, including headings glued onto
paragraphs, note lines glued together and two live-session rows glued into one.

Where it is applied: in the sentence splitter (`Rag._sentences`), not at chunk
build time. `clean/chunks.jsonl` therefore stays byte-identical
(`70864a8012d367c0`), which keeps the two committed provider indexes
(`chunks_gemini.jsonl`, `chunks_sovereigneg.jsonl`) describing the corpus they
were built from - rebuilding those needs an embedding API, and no paid API is
allowed here. The sentence vectors are rebuilt from the new split: 396 sentences,
was 421.

## Measured alone

Deployed extractive path (`Rag(use_dense=False, use_static_vectors=True)`), the
same grader (`eval/grade_rules.py`, `LENGTH_FACTOR = 3.0`), the same question
files, nothing else changed.

| set | before | after | full | too long | what moved |
|---|---|---|---|---|---|
| 30 | 21/30 | **22/30** | 22 | 1 | `t05` gained |
| 10 | 7/10 | **7/10** | 7 | 0 | nothing |

`t05` ("تسجيلات الكورسات المدفوعة بتتخزن فين؟", where the paid courses' recordings
are stored) used to answer from a live-session line; it now answers
`YouTube for free courses and in a private Google Drive folder for paid courses`,
which is the right fact on the right page.

`x09` still fails, and the fix changes *why*: the repaired sentence is one
quotable sentence now, and it ranks 307th of 333 candidates. The miss is ranking,
not truncation. The truncated half line it used to produce is gone, so nothing can
pass x09 by quoting it any more.

## What else moved with the sentence list

* `data/index/sentences.npy` + `data/index/meta.json`: rebuilt (396 sentences, 384
  dims, corpus sha256 unchanged).
* `data/index/doc2query.jsonl`: the 821 generated questions keep their text; their
  `sent_idx` pointers were re-derived against the new sentence list (726 exact, 95
  now point at the merged sentence that contains their sentence, 0 dropped). The
  question vectors (`doc2query.npy`) are untouched.
* `reports/baseline_frozen.json` and the README's frozen-baseline table: rerun on
  the new corpus (`filter` 22 at 3x).
* README: the evaluation row and the gate paragraph now read 22/30; the bar stays
  at 21, where it was set for the grader fix, not for this.
