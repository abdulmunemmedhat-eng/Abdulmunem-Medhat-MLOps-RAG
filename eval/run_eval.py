"""Run the test set through the assistant and write a results table."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.normalize import fold_arabic, search_form  # noqa: E402
from src.rag import Rag  # noqa: E402

QS = ROOT / "eval" / "questions.jsonl"
OUT_CSV = ROOT / "eval" / "results.csv"
OUT_MD = ROOT / "eval" / "results.md"
CHANNEL_HINT = ["hello@mlopsmena", "discord", "whatsapp", "telegram", "ديسكورد", "واتساب", "تيليجرام"]


def norm(text: str) -> str:
    return search_form(fold_arabic(text)).replace(" ", "")


def grade(item: dict, res: dict) -> tuple[bool, str]:
    ans = res["answer"]
    if item["oos"]:
        ok = res["refused"] and any(h in ans.lower() for h in CHANNEL_HINT)
        return ok, "refused with community channels" if ok else "did not refuse with channels"
    if res["refused"]:
        return False, "refused an in-scope question"
    page_ok = res["page"] in item["pages"]
    kw_ok = any(norm(k) in norm(ans) for k in item["keywords"])
    if page_ok and kw_ok:
        return True, "citation and content match"
    if not kw_ok:
        return False, "answer does not contain the expected fact"
    return False, f"right fact but cited page {res['page']} (expected {item['pages']})"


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
            "best_dense": res["best_dense"], "best_bm25": res["best_bm25"],
        })
        print(f"{'PASS' if ok else 'FAIL'} {item['id']}: {item['q'][:60]} -> {why}")
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(1 for r in rows if r["pass"] == "PASS")
    md = [f"# Evaluation - {n_pass}/{len(rows)} passed", "",
          "| id | lang | question | expected | bot answer | cited | pass |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['lang']} | {r['question']} | {r['expected']} | {r['actual'][:220]} | "
                  f"{r['cited_section'][:40]} p{r['cited_page']} | {r['pass']} |")
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\n{n_pass}/{len(rows)} passed -> {OUT_MD}")


if __name__ == "__main__":
    main()
