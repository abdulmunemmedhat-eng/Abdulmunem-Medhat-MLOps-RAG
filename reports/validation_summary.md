# Three test sets, measured separately

| set | questions | passed | in-scope | out-of-scope | used for tuning? |
|---|---|---|---|---|---|
| dev (`eval/questions.jsonl`) | 26 | 19 | 15/22 | 4/4 | yes |
| validation 1 (`eval/validation.jsonl`) | 14 | 9 | 5/10 | 4/4 | only to diagnose the refusal rule |
| validation 2 (`eval/validation2.jsonl`) | 14 | 5 | 3/10 | 2/4 | written after the fix, one run |

All three are frozen from here.

## The refusal rule after the fix

Refusal is decided from retrieval, not from how the question is phrased:

```
weak_retrieval = best_dense < 0.80 and best_bm25 < 3.0        # nothing matched
no_real_match  = unknown_ratio >= 0.5 and best_dense < 0.855
                 and best_bm25 < 6.0                          # asks about things absent from the corpus
refuse if weak_retrieval or no_real_match
```

Egyptian colloquial function words (هتكون، بيقروا، اقدر، هرجع، بيدير، فلوسي ...) are stripped
before any counting, so they no longer count as unknown words. That change alone took the
Egyptian questions in validation 1 from 3/10 to 4/10 and stopped six wrong refusals.

## Why out-of-scope detection is still the weak part

The score distributions overlap, so no threshold separates the two classes:

| | in-scope examples | out-of-scope examples |
|---|---|---|
| best BM25 | v09 2.30, w05 2.89, v01 2.96 | w12 9.84, w13 10.59, v14 5.11 |
| best dense | g02 0.781, v04 0.776 | x04 0.847, x01 0.820 |
| unknown ratio | v04 0.60, w03 0.75, w10 0.60 | w13 0.40 |

"بكام تذكرة القطار من القاهرة لأسيوط؟" scores 9.84 on BM25 because the corpus is full of
Cairo and Assiut; "أقدر أدفع إزاي؟" scores 2.30 because it uses a colloquial verb. A
score threshold cannot tell those apart. Two variants of the rule were measured and gave
the same total across the three sets (33/54); the version above is kept because it decides
from retrieval and only lets the unknown-word signal confirm a weak match.

## Other known failures

* Arabic sentences built from mixed Arabic/Latin lines can come out in the wrong word
  order ("10 ورشة أسيو ط يوم" for "ورشة أسيوط يوم ١٠ ديسمبر"). This is an extraction
  limitation on RTL runs, and it costs a07 (workshop date) on the dev set.
* The book-club presenter name is missing from the cleaned Arabic text (the line splits
  around "Presenter: Eng."), so g02 cannot answer it.
* e01 cites page 8 (academy speakers, where the founder is also named) rather than the
  team page 5.
