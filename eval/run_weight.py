"""Apply the trained sentence weight to the two hand-written sets and grade it.

    python3 eval/run_weight.py                  # baseline vs weighted, both sets
    python3 eval/run_weight.py --write-readme   # (not used) keep tables in reports/

Every answer comes from the deployed extractive path (`Rag.answer(...,
mode="extractive", answer_span="sentence")`): same refusal decision, same junk
filter, same answer text.  The only difference between the two columns is
`Rag(sentence_weight=...)`, which orders the candidate sentences by the five
weighted features instead of the hand-tuned score.

`pass` and `full` are `eval/grade_rules.py`, the same rules every other table in
reports/ uses; `gold_chars` comes from the same corpus sentence pool.

A question that passes in the first column and not in the second is printed with
the answer it got, the page it cited and the reason the grader gave it, so a
drop is always visible with its cause instead of only as a count.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from grade_rules import grade_row, gold_chars, sentence_pool  # noqa: E402
from src.rag import Rag  # noqa: E402

SETS = {"30": ROOT / "eval" / "questions30.jsonl",
        "10": ROOT / "eval" / "questions_holdout.jsonl"}
WEIGHT_FILE = ROOT / "src" / "sentence_weights.json"


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def run(rag: Rag, items: list[dict], pool) -> list[dict]:
    out = []
    for item in items:
        res = rag.answer(item["q"], mode="extractive", answer_span="sentence")
        graded = grade_row(item, res, gold_chars(item, pool))
        out.append({"id": item["id"], "lang": item["lang"], "question": item["q"],
                    "expected": item["expect"], "expected_pages": ";".join(map(str, item["pages"])),
                    "actual": res["answer"].replace("\n", " / "),
                    "cited_section": res["section"], "cited_page": res["page"],
                    "refused": res["refused"],
                    "pass": "PASS" if graded["pass"] else "FAIL",
                    "full": "PASS" if graded["full"] else "FAIL",
                    "too_long": "YES" if graded["too_long"] else "",
                    "answer_chars": graded["answer_chars"],
                    "evidence_chars": graded["evidence_chars"],
                    "gold_chars": graded["gold_chars"],
                    "why": graded["why"]})
    return out


def summarize(rows: list[dict]) -> dict:
    return {"pass": sum(1 for r in rows if r["pass"] == "PASS"),
            "full": sum(1 for r in rows if r["full"] == "PASS"),
            "too_long": sum(1 for r in rows if r["too_long"] == "YES"),
            "mean_evidence_chars": round(mean(r["evidence_chars"] for r in rows), 1),
            "mean_answer_chars": round(mean(r["answer_chars"] for r in rows), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", default=str(WEIGHT_FILE))
    ap.add_argument("--out", default=str(ROOT / "reports" / "eval_weight.json"))
    args = ap.parse_args()

    weight = json.loads(Path(args.weight).read_text())
    base = Rag(use_dense=False, use_static_vectors=True)
    weighted = Rag(use_dense=False, use_static_vectors=True, sentence_weight=weight)
    pool = sentence_pool(base)

    result = {"weight_file": str(Path(args.weight).relative_to(ROOT)),
              "setting": weight.get("setting"), "sets": {}}
    for name, path in SETS.items():
        items = load(path)
        b_rows = run(base, items, pool)
        w_rows = run(weighted, items, pool)
        b, w = summarize(b_rows), summarize(w_rows)
        dropped = [r["id"] for r, wr in zip(b_rows, w_rows)
                   if r["pass"] == "PASS" and wr["pass"] != "PASS"]
        gained = [r["id"] for r, wr in zip(b_rows, w_rows)
                  if r["pass"] != "PASS" and wr["pass"] == "PASS"]
        result["sets"][name] = {"baseline": b, "weighted": w,
                                "dropped": dropped, "gained": gained}
        for label, rows in (("base", b_rows), ("weight", w_rows)):
            out = Path(args.out).with_name(f"{Path(args.out).stem}_{label}_{name}.csv")
            with out.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(f"[{name}] baseline  pass {b['pass']}/{len(items)}  full {b['full']}  "
              f"too long {b['too_long']}  mean evidence {b['mean_evidence_chars']} chars")
        print(f"[{name}] weighted  pass {w['pass']}/{len(items)}  full {w['full']}  "
              f"too long {w['too_long']}  mean evidence {w['mean_evidence_chars']} chars")
        print(f"[{name}] dropped {dropped} · gained {gained}")
        for r, wr in zip(b_rows, w_rows):
            if r["pass"] != wr["pass"]:
                print(f"    {r['id']}: {r['pass']} -> {wr['pass']}  "
                      f"(page {r['cited_page']} -> {wr['cited_page']}) {wr['why'][:90]}")
                print(f"       q: {r['question']}")
                print(f"       expected: {r['expected']} on {r['expected_pages']}")
                print(f"       was: {r['actual'][:120]}")
                print(f"       now: {wr['actual'][:120]}")

    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
