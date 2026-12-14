"""Run every evaluation set through one loaded index and print a comparison table.

    python3 eval/run_all.py before   # writes reports/eval_all_before.md
    python3 eval/run_all.py after

One process, one model load, so the six sets are measured under identical
conditions and the numbers can be compared across corpora.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_set import grade, strict_ok          # noqa: E402
from src.rag import Rag, analyze                   # noqa: E402

SETS = ["questions.jsonl", "validation.jsonl", "validation2.jsonl",
        "questions30.jsonl", "holdout15.jsonl", "traps5.jsonl"]


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    span = sys.argv[2] if len(sys.argv) > 2 else "window"
    rag = Rag(use_dense=True)
    print(f"chunks: {len(rag.chunks)}")
    results = {}
    for name in SETS:
        path = ROOT / "eval" / name
        items = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        passed = r1 = r3 = r5 = 0
        rr = 0.0
        n_recall = 0
        strict_pass = false_reject = 0
        traps = 0
        true_reject = 0
        for item in items:
            res = rag.answer(item["q"], mode="extractive", answer_span=span)
            ok, _ = grade(item, res)
            passed += int(ok)
            if not item["oos"]:
                strict_pass += int(strict_ok(item, res))
                ranked = rag.retrieve(analyze(item["q"]), k=5)
                pages = [r["chunk"]["page"] for r in ranked]
                first = next((i + 1 for i, pg in enumerate(pages) if pg in item["pages"]), 0)
                n_recall += 1
                r1 += int(first == 1)
                r3 += int(0 < first <= 3)
                r5 += int(first > 0)
                rr += (1.0 / first) if first else 0.0
                if res["refused"]:
                    false_reject += 1
            else:
                traps += 1
                true_reject += int(res["refused"])
        results[name] = {
            "n": len(items), "pass": passed, "strict": strict_pass,
            "r1": r1, "r3": r3, "r5": r5, "n_recall": n_recall,
            "mrr": round(rr / max(1, n_recall), 3),
            "false_reject": false_reject, "true_reject": true_reject, "traps": traps,
        }
        r = results[name]
        print(f"{name:22s} acc {passed}/{len(items)}  strict {strict_pass}/{n_recall}  "
              f"R@1 {r1}/{n_recall}  R@3 {r3}/{n_recall}  R@5 {r5}/{n_recall}  "
              f"MRR {r['mrr']:.3f}  falseRej {false_reject}  trueRej {true_reject}/{traps}")
    out = ROOT / "reports" / f"eval_all_{tag}.json"
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
