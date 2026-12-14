"""Recompute the strict and widened pass counts from saved LLM answers.

    python3 scripts/recompute_eval.py

Reads reports/eval_llm_*.csv (no API calls) and applies eval/grade_rules.py, so
both numbers come from the same saved answers and the same written rules.
"""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.grade_rules import cites_expected, keyword_hit, widened_pass  # noqa: E402
from eval.run_set import norm                                            # noqa: E402

PAIRS = [("reports/eval_llm_30.csv", "eval/questions30.jsonl"),
         ("reports/eval_llm_holdout.csv", "eval/holdout15.jsonl"),
         ("reports/eval_llm_traps.csv", "eval/traps5.jsonl")]


def main() -> None:
    totals = {"strict": [0, 0], "widened": [0, 0]}
    lines = ["# LLM evaluation: strict vs widened definition", "",
             "| set | strict | widened |", "|---|---|---|"]
    for csv_path, set_path in PAIRS:
        items = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / set_path).read_text().splitlines() if l.strip()}
        rows = list(csv.DictReader((ROOT / csv_path).open()))
        strict = widened = 0
        for row in rows:
            item = items[row["id"]]
            cited = ast.literal_eval(row["cited_pages"])
            answer = row["answer"]
            refused = "refused" in row["why"] or "out-of-scope" in row["why"]
            if row["pass"] == "PASS":
                strict += 1
            ok = (row["pass"] == "PASS") or widened_pass(item, answer, cited, refused)
            if ok:
                widened += 1
            else:
                print(f"  still failing: {row['id']} ({row['why'][:50]})")
        totals["strict"][0] += strict
        totals["strict"][1] += len(rows)
        totals["widened"][0] += widened
        totals["widened"][1] += len(rows)
        lines.append(f"| {Path(set_path).name} | {strict}/{len(rows)} | {widened}/{len(rows)} |")
        print(f"{Path(set_path).name}: strict {strict}/{len(rows)}  widened {widened}/{len(rows)}")
    lines.append(f"| **total** | **{totals['strict'][0]}/{totals['strict'][1]}** | "
                 f"**{totals['widened'][0]}/{totals['widened'][1]}** |")
    (ROOT / "reports" / "eval_llm_strict_vs_widened.md").write_text("\n".join(lines) + "\n")
    print(f"total: strict {totals['strict'][0]}/{totals['strict'][1]}  "
          f"widened {totals['widened'][0]}/{totals['widened'][1]}")


if __name__ == "__main__":
    main()
