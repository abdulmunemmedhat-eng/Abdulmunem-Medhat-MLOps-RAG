"""Held-out validation set: written after tuning and run once. Do not tune on it."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from run_eval import grade  # noqa: E402
from src.rag import Rag  # noqa: E402

QS = ROOT / "eval" / "validation.jsonl"
OUT_CSV = ROOT / "eval" / "validation_results.csv"
OUT_MD = ROOT / "eval" / "validation_results.md"


def main() -> None:
    items = [json.loads(l) for l in QS.read_text().splitlines() if l.strip()]
    rag = Rag(use_dense=True)
    rows = []
    for item in items:
        res = rag.answer(item["q"])
        ok, why = grade(item, res)
        rows.append({
            "id": item["id"], "lang": item["lang"], "question": item["q"],
            "expected": item["expect"], "expected_pages": item["pages"],
            "actual": res["answer"].replace("\n", " / "),
            "cited_section": res["section"], "cited_page": res["page"],
            "refused": res["refused"], "pass": "PASS" if ok else "FAIL", "why": why,
        })
        print(f"{'PASS' if ok else 'FAIL'} {item['id']}: {item['q'][:55]} -> {why}")
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(1 for r in rows if r["pass"] == "PASS")
    md = [f"# Held-out validation - {n_pass}/{len(rows)} passed", "",
          "Written after tuning, run once, not used for any further adjustment.", "",
          "| id | question | expected | bot answer | cited | pass |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['question']} | {r['expected']} | {r['actual'][:220]} | "
                  f"{r['cited_section'][:40]} p{r['cited_page']} | {r['pass']} |")
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\n{n_pass}/{len(rows)} passed -> {OUT_MD}")


if __name__ == "__main__":
    main()
