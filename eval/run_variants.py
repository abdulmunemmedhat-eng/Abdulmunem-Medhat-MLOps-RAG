"""Measure the six settings on both question sets, with the final grader.

    python3 eval/run_variants.py                     # the six settings, 30 and 10
    python3 eval/run_variants.py --sets 30           # one set
    python3 eval/run_variants.py --controls          # the two extra controls as well
    python3 eval/run_variants.py --factors 2.5,3,4   # the length sensitivity sweep
    python3 eval/run_variants.py --write-readme      # rewrite the README block

Every row is graded by `eval/grade_rules.py`: the keyword has to stand as its
own word in a sentence whose own page is an expected page, and an answer whose
quoted sentences are longer than `LENGTH_FACTOR` times its reference length is
flagged "too long" and is not a full pass. The length factor is one constant in
the grader; `--factors` re-grades the same answers at each value, so the sweep
measures the rule and not a second retrieval run.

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

Per-question tables land next to the JSON as <out>_<setting>_<set>.csv.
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

from frozen_block import apply_block, render_report  # noqa: E402
from grade_rules import (CHANNEL_HINT, LENGTH_FACTOR, grade_row, gold_chars,  # noqa: E402
                         sentence_pool)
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

SENSITIVITY = "2.5,3,4"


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


def collect(rag: Rag, items: list[dict], span: str) -> list[dict]:
    """The answers, once: every factor grades this same list, no second run."""
    return [{"item": item, "res": rag.answer(item["q"], mode="extractive", answer_span=span)}
            for item in items]


def summarize(name: str, set_name: str, answers: list[dict], gold: dict[str, int],
              factor: float) -> dict:
    rows = []
    for entry in answers:
        item, res = entry["item"], entry["res"]
        graded = grade_row(item, res, gold.get(item["id"], 0), length_factor=factor)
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
            "length_limit": graded["length_limit"],
            "old_grader": "PASS" if legacy_grade(item, res) else "FAIL",
            "why": graded["why"],
        })
    n = len(rows)
    return {
        "setting": name, "set": set_name, "n": n, "length_factor": factor,
        "pass": sum(1 for r in rows if r["pass"] == "PASS"),
        "full": sum(1 for r in rows if r["full"] == "PASS"),
        # passing answers that were flagged, which is what "too long" means in a
        # table: a failing row is not a row the length rule cost anybody
        "too_long": sum(1 for r in rows if r["too_long"] == "YES" and r["pass"] == "PASS"),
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
        head += [f"{s}: pass", f"{s}: full", f"{s}: too long", f"{s}: mean chars"]
    head += [f"old grader {s}" for s in sets]
    lines = ["| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for name in names:
        row = [name]
        for s in sets:
            row += [str(cell(name, s, "pass")), str(cell(name, s, "full")),
                    str(cell(name, s, "too_long")),
                    str(cell(name, s, "mean_answer_chars"))]
        row += [str(cell(name, s, "old")) for s in sets]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def rank(full: dict[str, int], passed: dict[str, int]) -> list[str]:
    """The settings, best first, by full passes; `pass` and the name break ties."""
    return sorted(full, key=lambda s: (-full[s], -passed[s], s))


def sensitivity(answers: dict[tuple[str, str], list[dict]], gold_by_set: dict[str, dict],
                names: list[str], sets: list[str], factors: list[float]) -> dict:
    """Re-grade the same answers at every factor and compare the ordering."""
    per_factor: dict[str, dict] = {}
    for factor in factors:
        key = f"{factor:g}"
        per_factor[key] = {}
        for set_name in sets:
            per_factor[key][set_name] = {
                name: summarize(name, set_name, answers[(name, set_name)],
                                gold_by_set[set_name], factor)
                for name in names
            }

    primary = sets[0]
    rankings = {}
    for key, by_set in per_factor.items():
        full = {n: by_set[primary][n]["full"] for n in names}
        passed = {n: by_set[primary][n]["pass"] for n in names}
        rankings[key] = rank(full, passed)

    first = rankings[next(iter(rankings))]
    stable = all(r == first for r in rankings.values())
    moved = {}
    for name in names:
        positions = [rankings[key].index(name) + 1 for key in rankings]
        if len(set(positions)) > 1:
            moved[name] = {key: pos for key, pos in zip(rankings, positions)}

    # the length rule only gates `full`; `pass` cannot move with the factor. That
    # is checked rather than assumed, so the claim in the report is measured.
    pass_moves = {}
    for name in names:
        for set_name in sets:
            values = {key: per_factor[key][set_name][name]["pass"] for key in per_factor}
            if len(set(values.values())) > 1:
                pass_moves[f"{name}/{set_name}"] = values

    return {
        "factors": [f"{f:g}" for f in factors],
        "primary_set": primary,
        "per_factor": {
            key: {set_name: {n: {k: per_factor[key][set_name][n][k]
                                 for k in ("pass", "full", "too_long")}
                             for n in names}
                  for set_name in sets}
            for key in per_factor
        },
        "ranking_by_factor": rankings,
        "stable": stable,
        "moved": moved,
        "pass_moves_with_factor": pass_moves,
        "reference_chars": {s: per_factor[list(per_factor)[0]][s][names[0]]["mean_gold_chars"]
                            for s in sets},
    }


def previous_summary() -> dict:
    """The table this run replaces, for the report's before/after columns."""
    path = ROOT / "reports" / "variants_graderfix.json"
    if not path.exists():
        return {}
    old = json.loads(path.read_text())
    out: dict[str, dict] = {}
    for r in old:
        out.setdefault(r["setting"], {})[r["set"]] = {
            "pass": r["pass"], "full": r["full"], "length_factor": 2.0}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default=None, help="comma separated, default: the six")
    ap.add_argument("--controls", action="store_true", help="add the two control settings")
    ap.add_argument("--sets", default="30,10")
    ap.add_argument("--length-factor", type=float, default=LENGTH_FACTOR,
                    help=f"the frozen table's factor (default: LENGTH_FACTOR = {LENGTH_FACTOR})")
    ap.add_argument("--factors", default=None,
                    help=f"the sensitivity sweep, default: {SENSITIVITY}; "
                         "--factors '' skips it")
    ap.add_argument("--out", default=str(ROOT / "reports" / "baseline_frozen.json"))
    ap.add_argument("--write-readme", action="store_true",
                    help="rewrite the README's frozen-baseline block from this run")
    args = ap.parse_args()

    settings = dict(SETTINGS)
    if args.controls:
        settings.update(CONTROLS)
    names = ([v.strip() for v in args.settings.split(",") if v.strip()]
             if args.settings else list(settings))
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    factors = ([args.length_factor] if args.factors is None
               else [float(f) for f in args.factors.split(",") if f.strip()])
    if args.factors is None:
        factors = [args.length_factor] + [float(f) for f in SENSITIVITY.split(",")
                                          if float(f) != args.length_factor]
    factors = sorted(set(factors))

    rags: dict[str, Rag] = {}

    def rag_for(kwargs: dict) -> Rag:
        key = json.dumps(kwargs, sort_keys=True)
        if key not in rags:
            rags[key] = Rag(use_dense=False, use_static_vectors=True, **kwargs)
        return rags[key]

    items = {s: load(SETS[s]) for s in sets}
    pool = sentence_pool(rag_for(dict(junk_filter=True)))
    gold_by_set = {s: {i["id"]: gold_chars(i, pool) for i in items[s]} for s in sets}

    answers: dict[tuple[str, str], list[dict]] = {}
    for name in names:
        kwargs, span = settings[name]
        rag = rag_for(kwargs)
        for set_name in sets:
            answers[(name, set_name)] = collect(rag, items[set_name], span)

    results = []
    for name in names:
        for set_name in sets:
            out = summarize(name, set_name, answers[(name, set_name)],
                            gold_by_set[set_name], args.length_factor)
            results.append(out)
            print(f"{name:20s} {set_name:>2s}: full {out['full']}/{out['n']} "
                  f"| pass {out['pass']} | too long {out['too_long']} "
                  f"| chars {out['mean_answer_chars']:.0f} "
                  f"| old {out['old']}/{out['n']}")

    sens = sensitivity(answers, gold_by_set, names, sets, factors) if len(factors) > 1 else None

    payload = {
        "generated": "2026-12-20",
        "length_factor": args.length_factor,
        "sets": sets,
        "settings": names,
        "results": results,
        "sensitivity": sens,
        "previous": previous_summary(),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    for r in results:
        slug = r["setting"].replace("+", "_plus_")
        path = out_path.with_name(f"{out_path.stem}_{slug}_{r['set']}.csv")
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r["rows"][0]))
            w.writeheader()
            w.writerows(r["rows"])

    print("\n" + table(results, sets))
    if sens:
        print("\nlength sensitivity, full passes on the "
              f"{sens['primary_set']}-question set")
        head = "| factor | " + " | ".join(names) + " |"
        print(head)
        print("|" + "---|" * (len(names) + 1))
        for key in sens["factors"]:
            cells = [str(sens["per_factor"][key][sens["primary_set"]][n]["full"])
                     for n in names]
            print(f"| {key}x | " + " | ".join(cells) + " |")
        print(f"ordering stable across {', '.join(sens['factors'])}x: {sens['stable']}")
        if sens["moved"]:
            print(f"moved: {json.dumps(sens['moved'], ensure_ascii=False)}")
        print(f"pass counts move with the factor: {bool(sens['pass_moves_with_factor'])}")

    report = out_path.with_name(f"{out_path.stem}_{payload['generated']}.md")
    report.write_text(render_report(payload))
    print(f"\n-> {report}")

    if args.write_readme:
        readme = ROOT / "README.md"
        text = readme.read_text()
        new = apply_block(text, payload)
        if new != text:
            readme.write_text(new)
            print("\nREADME.md frozen-baseline block rewritten from this run")
        else:
            print("\nREADME.md frozen-baseline block already matches this run")

    print(f"\n-> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
