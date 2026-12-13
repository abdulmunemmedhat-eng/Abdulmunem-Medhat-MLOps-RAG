"""Same five questions, extractive vs LLM. Verifies each citation against the PDF page.

    python eval/compare_modes.py              # both modes (LLM needs a key)
    python eval/compare_modes.py --extractive # only the no-LLM path
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

from src import extract, llm  # noqa: E402
from src.normalize import normalize_block, search_form  # noqa: E402
from src.rag import Rag  # noqa: E402

QUESTIONS = [
    ("eg", "مين اللي بيقدم نادي الكتاب؟"),
    ("eg", "الورشة هتكون فين؟"),
    ("eg", "أقدر أدفع إزاي؟"),
    ("ar", "كم عدد المشتركين في قناة اليوتيوب؟"),
    ("oos", "بكام تذكرة القطار من القاهرة لأسيوط؟"),
]
PDF = ROOT / "data" / "raw" / "mlops-mena-knowledge-base-messy.pdf"


def page_text(page_no: int) -> str:
    with pymupdf.open(PDF) as doc:
        return " ".join(line.text for line in extract._page_lines(doc[page_no - 1]))


def _tokens(text: str) -> list[str]:
    """Tokens after the same normalisation the pipeline applies (digits, dates)."""
    return search_form(normalize_block(text)[0]).split()


def citation_ok(evidence: str, page: int | None) -> str:
    """Does the quoted evidence actually appear on the cited page?

    Compared token by token (Arabic-Indic digits and punctuation are normalised
    on both sides), with 80% of the evidence's words required to be present.
    """
    if not page or not evidence:
        return "n/a"
    want = [t for t in _tokens(evidence) if len(t) > 2]
    if not want:
        return "n/a"
    have = set(_tokens(page_text(page)))
    hit = sum(1 for t in want if t in have) / len(want)
    return f"yes ({hit:.0%})" if hit >= 0.8 else f"NO ({hit:.0%})"


def main() -> None:
    modes = ["extractive"]
    if "--extractive" not in sys.argv:
        modes = ["extractive", "auto"]
        print("LLM provider:", llm.available() or "none configured")
    rag = Rag(use_dense=True)
    rows = []
    for mode in modes:
        print(f"\n===== mode={mode}")
        for kind, question in QUESTIONS:
            res = rag.answer(question, mode=mode)
            check = citation_ok(res["evidence"], res["page"])
            print(f"[{kind}] {question}")
            meta = llm.LAST_USAGE if res["mode"] == "llm" else {}
            print(f"   mode={res['mode']} refused={res['refused']} page={res['page']} "
                  f"section={res['section'][:40]!r} citation_matches_page={check}")
            if meta:
                print(f"   model={meta.get('model')} usage={meta.get('usage')}")
            if res.get("llm_error"):
                print(f"   llm_error={res['llm_error'][:160]}")
            print("   " + res["answer"].replace("\n", " | ")[:220])
            rows.append({"mode": mode, "kind": kind, "question": question,
                         "answer": res["answer"], "section": res["section"],
                         "page": res["page"], "refused": res["refused"],
                         "citation_ok": check, "run_mode": res["mode"]})
    out = ROOT / "eval" / "mode_comparison.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
