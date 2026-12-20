"""Measure the six settings on both question sets, with the fixed grader.

    python3 eval/run_variants.py                 # the six settings, 30 and 10
    python3 eval/run_variants.py --sets 30       # one set
    python3 eval/run_variants.py --controls      # the two extra controls as well

Every row is graded by `eval/grade_rules.py`: the keyword has to stand as its
own word in a sentence whose own page is an expected page, and an answer longer
than twice its reference length is flagged "too long" and is not a full pass.
The same rows are also graded by the substring grader this run replaced, so the
old number and the new number sit side by side for the same answers.

Settings
  base            the path before any of this work: one sentence, no filter
  filter          + the sentence-shape junk filter (the deployed default)
  expand          one sentence with its neighbours, no filter
  filter+expand   both
  two             the winning sentence with its neighbours, then the next-best
                  sentence with its own neighbours
  doc2query       matching question-to-question against questions generated
                  offline for every sentence

Controls (--controls), for reading the two changes apart
  two-nofilter, doc2query-nofilter

Per-question tables land next to the JSON as variants_graderfix_<setting>_<set>.csv.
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

from grade_rules import CHANNEL_HINT, gold_chars, grade_row, sentence_pool  # noqa: E402
from src.normalize import fold_arabic, search_form  # noqa: E402
from src.rag import Rag  # noqa: E402

SETS = {
    "30": ROOT / "eval" / "questions30.jsonl",
    "10": ROOT / "eval" / "questions_holdout.jsonl",
}

SETTINGS = {
    "base": (dict(junk_filter=False), "sentence"),
    "filter": (dict(junk_filter=True), "sentence"),
    "expand": (dict(junk_filter=False), "window"),
    "filter+expand": (dict(junk_filter=True), "window"),
    "two": (dict(junk_filter=True), "two"),
    "doc2query": (dict(junk_filter=True, doc2query=True), "sentence"),
}

CONTROLS = {
    "two-nofilter": (dict(junk_filter=False), "two"),
    "doc2query-nofilter": (dict(junk_filter=False, doc2query=True), "sentence"),
}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def legacy_norm(text: str) -> str:
    return search_form(fold_arabic(text)).replace(" ", "")


def legacy_grade(item: dict, res: dict) -> bool:
    """The grader this run replaced: substring keyword, page anywhere in the answer."""
    ans = res["answer"]
    if item["oos"]:
        return bool(res["refused"]) and any(h in ans.lower() for h in CHANNEL_HINT)
    if res["refused"]:
        return False
    return (res["page"] in item["pages"]
            and any(legacy_norm(k) in legacy_norm(ans) for k in item["keywords"]))


def run(name: str, items: list[dict], gold: dict[str, int], rag: Rag, span: str) -> dict:
    rows = []
    for item in items:
        res = rag.answer(item["q"], mode="extractive", answer_span=span)
        graded = grade_row(item, res, gold.get(item["id"], 0))
        rows.append({
            "id": item["id"], "lang": item["lang"], "question": item["q"],
            "expected": item["expect"], "actual": res["answer"].replace("\n", " / "),
            "cited_section": res["section"], "cited_page": res["page"],
            "fact_pages": ";".join(str(p) for p in res.get("evidence_pages", [])),
            "refused": res["refused"],
            "pass": "PASS" if graded["pass"] else "FAIL",
            "too_long": "YES" if graded["too_long"] else "",
            "full": "PASS" if graded["full"] else "FAIL",
            "answer_chars": graded["answer_chars"],
            "evidence_chars": graded["evidence_chars"], "gold_chars": graded["gold_chars"],
            "old_grader": "PASS" if legacy_grade(item, res) else "FAIL",
            "why": graded["why"],
        })
    n = len(rows)
    return {
        "setting": name, "n": n,
        "pass": sum(1 for r in rows if r["pass"] == "PASS"),
        "full": sum(1 for r in rows if r["full"] == "PASS"),
        "too_long": sum(1 for r in rows if r["too_long"] == "YES"),
        "old": sum(1 for r in rows if r["old_grader"] == "PASS"),
        "mean_answer_chars": round(mean(r["answer_chars"] for r in rows), 1),
        "mean_gold_chars": round(mean(r["gold_chars"] for r in rows), 1),
        "rows": rows,
    }


def table(results: list[dict], sets: list[str]) -> str:
    def cell(name: str, set_name: str, field: str):
        for r in results:
            if r["setting"] == name and r["set"] == set_name:
                return r[field]
        return "-"

    names = [r["setting"] for r in results if r["set"] == sets[0]]
    head = ["setting"]
    for s in sets:
        head += [f"{s}: full", f"{s}: pass", f"{s}: too long"]
    head += [f"mean answer chars {s}" for s in sets] + [f"old grader {s}" for s in sets]
    lines = ["| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for name in names:
        row = [name]
        for s in sets:
            row += [str(cell(name, s, "full")), str(cell(name, s, "pass")),
                    str(cell(name, s, "too_long"))]
        row += [str(cell(name, s, "mean_answer_chars")) for s in sets]
        row += [str(cell(name, s, "old")) for s in sets]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default=None, help="comma separated, default: the six")
    ap.add_argument("--controls", action="store_true", help="add the two control settings")
    ap.add_argument("--sets", default="30,10")
    ap.add_argument("--out", default=str(ROOT / "reports" / "variants_graderfix.json"))
    args = ap.parse_args()

    settings = dict(SETTINGS)
    if args.controls:
        settings.update(CONTROLS)
    names = ([v.strip() for v in args.settings.split(",") if v.strip()]
             if args.settings else list(settings))
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]

    rags: dict[str, Rag] = {}

    def rag_for(kwargs: dict) -> Rag:
        key = json.dumps(kwargs, sort_keys=True)
        if key not in rags:
            rags[key] = Rag(use_dense=False, use_static_vectors=True, **kwargs)
        return rags[key]

    results = []
    gold_by_set: dict[str, dict[str, int]] = {}
    for set_name in sets:
        items = load(SETS[set_name])
        pool = sentence_pool(rag_for(dict(junk_filter=True)))
        gold_by_set[set_name] = {i["id"]: gold_chars(i, pool) for i in items}

    for name in names:
        kwargs, span = settings[name]
        rag = rag_for(kwargs)
        for set_name in sets:
            out = run(name, load(SETS[set_name]), gold_by_set[set_name], rag, span)
            out["set"] = set_name
            results.append(out)
            print(f"{name:20s} {set_name:>2s}: full {out['full']}/{out['n']} "
                  f"| pass {out['pass']} | too long {out['too_long']} "
                  f"| chars {out['mean_answer_chars']:.0f} "
                  f"| old {out['old']}/{out['n']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for r in results:
        slug = r["setting"].replace("+", "_plus_")
        path = out_path.with_name(f"variants_graderfix_{slug}_{r['set']}.csv")
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r["rows"][0]))
            w.writeheader()
            w.writerows(r["rows"])
    print("\n" + table(results, sets))
    print(f"\n-> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
