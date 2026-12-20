"""The deployed extractive path, measured on eval/questions30.jsonl with no LLM.

    python3 eval/run_static.py                       # grade, print, write reports/
    python3 eval/run_static.py --fail-under 21       # exit 1 below the bar (make verify)
    python3 eval/run_static.py --out reports/x.csv   # where the table goes

This is the same object the Streamlit app builds: `Rag(use_dense=False,
use_static_vectors=True)` - BM25F + character n-grams + the committed e5-small
vectors, no encoder, no torch, no API key. Grading is `run_set.grade`, so the
number is comparable with every other table in reports/.

When the committed vectors do not match the corpus the app falls back to BM25
alone; this script falls back the same way and says so, because the bar has to
measure what the app actually serves.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from grade_rules import LENGTH_FACTOR, gold_chars, grade_row, sentence_pool  # noqa: E402
from run_set import grade  # noqa: E402
from src.rag import Rag  # noqa: E402

QS = ROOT / "eval" / "questions30.jsonl"


def build_rag() -> tuple[Rag, str | None]:
    """The app's own loader: static vectors, and BM25 alone if they are stale."""
    try:
        return Rag(use_dense=False, use_static_vectors=True), None
    except Exception as exc:  # noqa: BLE001 - the app falls back too, and says why
        return Rag(use_dense=False, use_static_vectors=False), f"{type(exc).__name__}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "eval30_static.csv"))
    ap.add_argument("--questions", default=str(QS),
                    help="the question set to run (default: eval/questions30.jsonl)")
    ap.add_argument("--fail-under", type=int, default=None,
                    help="exit 1 when fewer than this many of the questions pass")
    ap.add_argument("--quiet", action="store_true", help="print the total only")
    args = ap.parse_args()

    items = [json.loads(l) for l in Path(args.questions).read_text().splitlines() if l.strip()]
    rag, vector_error = build_rag()
    if vector_error:
        print(f"[warn] static vectors unusable, BM25 only: {vector_error}")
    print(f"path: {'static vectors' if rag.static_vectors else 'BM25 only'} "
          f"· {len(rag.chunks)} chunks · {len(items)} questions")

    pool = sentence_pool(rag)
    rows = []
    for item in items:
        res = rag.answer(item["q"])
        graded = grade_row(item, res, gold_chars(item, pool))
        ok, why = graded["pass"], graded["why"]
        rows.append({
            "id": item["id"], "lang": item["lang"], "question": item["q"],
            "expected": item["expect"], "expected_pages": item["pages"],
            "actual": res["answer"].replace("\n", " / "),
            "cited_section": res["section"], "cited_page": res["page"],
            "refused": res["refused"], "pass": "PASS" if ok else "FAIL", "why": why,
            "best_dense": res.get("best_dense"), "best_bm25": res.get("best_bm25"),
            "answer_chars": graded["answer_chars"],
            "evidence_chars": graded["evidence_chars"],
            "gold_chars": graded["gold_chars"],
            "too_long": "YES" if graded["too_long"] else "",
            "full": "PASS" if graded["full"] else "FAIL",
        })
        if not args.quiet:
            print(f"{'PASS' if ok else 'FAIL'} {item['id']}: {item['q'][:55]} -> {why}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    n_pass = sum(1 for r in rows if r["pass"] == "PASS")
    n_full = sum(1 for r in rows if r["full"] == "PASS")
    n_long = sum(1 for r in rows if r["too_long"] == "YES")
    print(f"\n{n_pass}/{len(rows)} passed | {n_full} full (not over {LENGTH_FACTOR:g}x the "
          f"reference length) | {n_long} flagged too long -> {out}")
    if args.fail_under is not None and n_pass < args.fail_under:
        print(f"FAIL: {n_pass}/{len(rows)} is below the {args.fail_under}/{len(rows)} bar")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
