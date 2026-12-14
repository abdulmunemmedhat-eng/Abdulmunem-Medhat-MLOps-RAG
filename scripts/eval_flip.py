"""Which questions changed verdict between the old corpus and the cleaned one.

    python3 scripts/eval_flip.py /tmp/chunks_old.jsonl clean/chunks.jsonl

Loads both indexes in one process and prints only the items whose PASS/FAIL
flipped, so a before/after table can be checked item by item.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.rag as rag_mod                      # noqa: E402
from eval.run_set import grade                 # noqa: E402

SETS = ["questions.jsonl", "validation.jsonl", "validation2.jsonl",
        "questions30.jsonl", "holdout15.jsonl", "traps5.jsonl"]


def run(chunks_path: Path) -> dict:
    rag_mod.CHUNKS = chunks_path
    rag = rag_mod.Rag(use_dense=True)
    out = {}
    for name in SETS:
        items = [json.loads(l) for l in (ROOT / "eval" / name).read_text().splitlines() if l.strip()]
        for item in items:
            res = rag.answer(item["q"], mode="extractive", answer_span="window")
            ok, why = grade(item, res)
            out[(name, item["id"])] = (ok, res["page"], why)
    return out


def main() -> None:
    old = run(Path(sys.argv[1]))
    new = run(Path(sys.argv[2]))
    gained = [k for k in old if new[k][0] and not old[k][0]]
    lost = [k for k in old if old[k][0] and not new[k][0]]
    print(f"gained {len(gained)}:")
    for k in gained:
        print(f"  + {k[0]} {k[1]}: page {old[k][1]} -> {new[k][1]} ({new[k][2]})")
    print(f"lost {len(lost)}:")
    for k in lost:
        print(f"  - {k[0]} {k[1]}: page {old[k][1]} -> {new[k][1]} ({new[k][2]})")


if __name__ == "__main__":
    main()
