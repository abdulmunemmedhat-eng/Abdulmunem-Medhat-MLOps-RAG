"""The refusal gate, measured on both sides.

    python3 eval/run_gate.py                    # the four sets, the gate only
    python3 eval/run_gate.py --quiet            # the four totals (make verify)
    python3 eval/run_gate.py eval/questions_egy12.jsonl

The gate has one definition, `Rag.refusal_signals`, and this script reads it
through `Rag.answer`, so what is measured here is what the app serves.  An
in-scope question fails when it is refused; an out-of-scope question fails when
it is answered.  No LLM, no key: the deployed extractive path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from run_static import build_rag  # noqa: E402

SETS = [
    ("questions30", ROOT / "eval" / "questions30.jsonl"),
    ("questions_final (the 8)", ROOT / "eval" / "questions_final.jsonl"),
    ("egy12 (colloquial, in scope)", ROOT / "eval" / "questions_egy12.jsonl"),
    ("out10 (out of scope)", ROOT / "eval" / "questions_out10.jsonl"),
]


def gate_rows(rag, items: list[dict]) -> list[dict]:
    """One row per question: was it refused, and what did the gate see."""
    rows = []
    for item in items:
        res = rag.answer(item["q"])
        rows.append({
            "id": item["id"], "q": item["q"], "oos": bool(item.get("oos")),
            "refused": bool(res["refused"]),
            "ok": bool(res["refused"]) == bool(item.get("oos")),
            "unknown_ratio": res.get("unknown_ratio"),
            "best_dense": res.get("best_dense"), "best_bm25": res.get("best_bm25"),
            "section": res.get("section", ""), "page": res.get("page"),
        })
    return rows


def summarise(rows: list[dict]) -> dict:
    inside = [r for r in rows if not r["oos"]]
    outside = [r for r in rows if r["oos"]]
    return {
        "in_total": len(inside),
        "in_answered": sum(1 for r in inside if not r["refused"]),
        "out_total": len(outside),
        "out_refused": sum(1 for r in outside if r["refused"]),
    }


def main(argv: list[str]) -> int:
    quiet = "--quiet" in argv
    argv = [a for a in argv if a != "--quiet"]
    rag, vector_error = build_rag()
    if vector_error:
        print(f"[warn] static vectors unusable, BM25 only: {vector_error}")
    sets = [(p.stem, Path(p)) for p in argv] or SETS
    failed = 0
    for name, path in sets:
        items = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        rows = gate_rows(rag, items)
        s = summarise(rows)
        for r in rows if not quiet else []:
            mark = "ok  " if r["ok"] else "FAIL"
            print(f"{mark} {r['id']}: refused={r['refused']!s:5s} "
                  f"unknown={r['unknown_ratio']} bm25={r['best_bm25']} "
                  f"dense={r['best_dense']}  {r['q'][:52]}")
        print(f"{name}: in-scope answered {s['in_answered']}/{s['in_total']} · "
              f"out-of-scope refused {s['out_refused']}/{s['out_total']}")
        failed += sum(1 for r in rows if not r["ok"])
    print("gate: " + ("green" if not failed else f"{failed} question(s) on the wrong side"))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
