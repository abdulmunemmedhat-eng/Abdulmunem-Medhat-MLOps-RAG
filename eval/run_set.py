"""Run one evaluation set through the extractive assistant and write a table.

    python3 eval/run_set.py eval/questions30.jsonl reports/eval30_before.md

Same grading as run_eval.py: an in-scope answer passes when the cited page is one
of the expected pages AND the expected fact appears in the answer; an
out-of-scope question passes when the bot refuses and points at the community
channels.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag import Rag, analyze  # noqa: E402

try:  # run_set is imported both as a top-level module and as eval.run_set
    from grade_rules import CHANNEL_HINT, grade_row, keyword_hit, norm  # noqa: E402,F401
except ImportError:  # pragma: no cover - the package import path
    from eval.grade_rules import CHANNEL_HINT, grade_row, keyword_hit, norm  # noqa: E402,F401


def strict_ok(item: dict, res: dict) -> bool:
    """The base sentence alone carries the fact (the narrowest reading)."""
    parts = res.get("evidence_parts") or [res.get("evidence", "")]
    return bool(parts) and res["page"] in item["pages"] and any(
        keyword_hit(k, parts[0]) for k in item["keywords"])


def grade(item: dict, res: dict, gold: int = 0) -> tuple[bool, str]:
    """Pass or fail, with the reason. The rules live in eval/grade_rules.py."""
    row = grade_row(item, res, gold)
    return row["pass"], row["why"]


def main() -> None:
    qs_path = Path(sys.argv[1])
    span = sys.argv[3] if len(sys.argv) > 3 else "sentence"
    out_md = Path(sys.argv[2])
    out_csv = out_md.with_suffix(".csv")
    items = [json.loads(l) for l in qs_path.read_text().splitlines() if l.strip()]
    rag = Rag(use_dense=True)
    rows = []
    r1 = r5 = rr = 0.0
    recall_total = 0
    for item in items:
        res = rag.answer(item["q"], mode="extractive", answer_span=span)
        # Recall@5: is a chunk from an expected page among the five retrieved?
        recall = None
        if not item["oos"]:
            ranked = rag.retrieve(analyze(item["q"]), k=5)
            pages = [r["chunk"]["page"] for r in ranked]
            first = next((i + 1 for i, pg in enumerate(pages) if pg in item["pages"]), 0)
            recall = first == 1
            recall_total += 1
            r1 += int(first == 1)
            r5 += int(first > 0)
            rr += (1.0 / first) if first else 0.0
        ok, why = grade(item, res)
        rows.append({
            "id": item["id"], "lang": item["lang"], "question": item["q"],
            "expected": item["expect"], "expected_pages": item["pages"],
            "actual": res["answer"].replace("\n", " / "),
            "cited_section": res["section"], "cited_page": res["page"],
            "refused": res["refused"], "pass": "PASS" if ok else "FAIL", "why": why,
            "best_dense": res["best_dense"], "best_bm25": res["best_bm25"],
            "recall_at_1": "" if recall is None else str(bool(recall)),
            "strict": "PASS" if (not item["oos"] and strict_ok(item, res)) else "FAIL",
        })
        print(f"{'PASS' if ok else 'FAIL'} {item['id']}: {item['q'][:52]} -> {why}")
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(1 for r in rows if r["pass"] == "PASS")
    md = [f"# Evaluation - {n_pass}/{len(rows)} passed", "",
          "| id | lang | question | expected | bot answer | cited | pass |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['lang']} | {r['question']} | {r['expected']} | {r['actual'][:220]} | "
                  f"{r['cited_section'][:40]} p{r['cited_page']} | {r['pass']} |")
    out_md.write_text("\n".join(md) + "\n")
    strict_pass = sum(1 for r in rows if r["strict"] == "PASS")
    false_reject = sum(1 for r in rows if bool(r["refused"]) and r["expected_pages"])
    traps = [r for r in rows if not r["expected_pages"]]
    true_reject = sum(1 for r in traps if bool(r["refused"]))
    print(f"strict {strict_pass} | false_reject {false_reject} | "
          f"true_reject {true_reject}/{len(traps)}")
    print(f"\n{n_pass}/{len(rows)} passed | Recall@1 {int(r1)}/{recall_total} "
          f"| Recall@5 {int(r5)}/{recall_total} | MRR {rr / max(1, recall_total):.3f} -> {out_md}")


if __name__ == "__main__":
    main()
