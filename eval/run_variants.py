"""Measure the ranking and answer-span experiments on both question sets.

    python3 eval/run_variants.py                       # every variant, 30 and 10
    python3 eval/run_variants.py --variants base,A      # pick variants
    python3 eval/run_variants.py --sets 30              # one set

Same grader as eval/run_set.py and eval/run_static.py, so every number here is
comparable with reports/.  For each variant and each set it prints the pass
count and the mean answer length in characters: a variant that passes more
questions by saying more is not the same as one that answers better, so the
length is reported next to the score.

Variants
  base   the deployed path: one sentence, no context, no generated questions
  A      rank_context: the sentence is ranked with its chunk title, section
         label and, for a table row, its column headers
  At     diagnostic: the same context for table rows only (78 of 421 sentences)
  B      answer_span="two": the winning sentence with its neighbours, plus a
         second sentence with its neighbours as a safety net
  AB     A and B together
  C      doc2query: matching is question-to-question against questions
         generated offline for every sentence
  CB     C and B together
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

from run_set import grade  # noqa: E402
from src.rag import Rag  # noqa: E402

SETS = {
    "30": ROOT / "eval" / "questions30.jsonl",
    "10": ROOT / "eval" / "questions_holdout.jsonl",
}

# variant -> (Rag kwargs, answer_span)
VARIANTS = {
    "base": (dict(), "sentence"),
    "A": (dict(rank_context=True), "sentence"),
    "At": (dict(rank_context="table"), "sentence"),
    "B": (dict(), "two"),
    "AB": (dict(rank_context=True), "two"),
    "C": (dict(doc2query=True), "sentence"),
    "CB": (dict(doc2query=True), "two"),
}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def run(name: str, items: list[dict], rag: Rag, span: str) -> dict:
    rows = []
    for item in items:
        res = rag.answer(item["q"], mode="extractive", answer_span=span)
        ok, why = grade(item, res)
        rows.append({
            "id": item["id"], "lang": item["lang"], "question": item["q"],
            "expected": item["expect"], "actual": res["answer"].replace("\n", " / "),
            "cited_section": res["section"], "cited_page": res["page"],
            "refused": res["refused"], "pass": "PASS" if ok else "FAIL", "why": why,
            "answer_chars": len(res["answer"]), "evidence_chars": len(res.get("evidence", "")),
        })
    n = len(rows)
    passed = sum(1 for r in rows if r["pass"] == "PASS")
    return {"variant": name, "n": n, "passed": passed,
            "mean_answer_chars": round(sum(r["answer_chars"] for r in rows) / n, 1),
            "mean_evidence_chars": round(sum(r["evidence_chars"] for r in rows) / n, 1),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="base,A,B,AB,C,CB")
    ap.add_argument("--sets", default="30,10")
    ap.add_argument("--out", default=str(ROOT / "reports" / "variants.json"))
    args = ap.parse_args()

    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    cache: dict[str, Rag] = {}
    results = []
    for name in names:
        kwargs, span = VARIANTS[name]
        key = json.dumps(kwargs, sort_keys=True)
        if key not in cache:
            cache[key] = Rag(use_dense=False, use_static_vectors=True, **kwargs)
        for set_name in sets:
            out = run(name, load(SETS[set_name]), cache[key], span)
            out["set"] = set_name
            results.append(out)
            print(f"{name:5s} {set_name:>2s}: {out['passed']}/{out['n']} "
                  f"| answer {out['mean_answer_chars']:.0f} chars "
                  f"| evidence {out['mean_evidence_chars']:.0f} chars")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    # one CSV per variant and set, so a failing question can be read back
    for r in results:
        path = out_path.with_name(f"variants_{r['variant']}_{r['set']}.csv")
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r["rows"][0]))
            w.writeheader()
            w.writerows(r["rows"])
    print(f"\n-> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
