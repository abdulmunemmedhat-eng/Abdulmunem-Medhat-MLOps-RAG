"""Every number in the README that the repository can produce, generated.

Problem 16: the README quoted counts that no file agreed with any more - "48
chunks" in the architecture diagram while `clean/chunks.jsonl` held 61, a vector
count from an older build, and pass counts typed by hand. A reader cannot tell a
stale number from a true one, so the documentation drifts away from the code.

This script reads the artifacts and writes what they say:

    python3 scripts/readme_stats.py --write    # rewrite the block and the {{TOKENS}}
    python3 scripts/readme_stats.py --check    # exit 1 when the README disagrees

Sources: `data/index/meta.json`, `clean/chunks.jsonl`, `data/clean_kb.jsonl`,
`eval/questions30.jsonl`, the recorded tables in `reports/*.csv`, and the bar in
the Makefile. Nothing here is typed by hand; two runs on the same files produce
the same README.

Scope, stated so nobody expects more than it does: this owns the numbers that
describe the current artifacts (corpus, chunks, vectors, and every recorded
evaluation table). Numbers that record a past run on another branch - the LLM
runs of 19 Dec on the 48-chunk corpus, the cost figures on the author's key -
are history, not artifacts, and stay as prose.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
README = ROOT / "README.md"
META = ROOT / "data" / "index" / "meta.json"
CHUNKS = ROOT / "clean" / "chunks.jsonl"
CLEAN = ROOT / "data" / "clean_kb.jsonl"
Q30 = ROOT / "eval" / "questions30.jsonl"
MAKEFILE = ROOT / "Makefile"
BASELINE = ROOT / "reports" / "baseline_frozen.json"

START = "<!-- STATS:START -->"
END = "<!-- STATS:END -->"

# every table whose pass count the README is allowed to state
SETS: list[tuple[str, str]] = [
    ("questions30 - static vectors (this build, no LLM)", "reports/eval30_static_after.csv"),
    ("questions30 - BM25 only (vectors refused)", "reports/eval30_static_before.csv"),
    ("questions_final (8 written blind) - static vectors", "reports/eval_final8.csv"),
    ("questions30 - LLM, strict (recorded run)", "reports/eval_llm_30.csv"),
    ("holdout17 - LLM, strict (recorded run)", "reports/eval_llm_holdout.csv"),
    ("traps - LLM, strict (recorded run)", "reports/eval_llm_traps.csv"),
    ("blind10 - LLM, strict (recorded run)", "reports/blind10_llm.csv"),
    ("blind10 - no-LLM (recorded on the no-llm branch)", "reports/blind10_no_llm.csv"),
    ("questions_unseen6 (6 sealed, run once on the final build)", "reports/eval_unseen6.csv"),
]


def _pass_count(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    passed = sum(1 for r in rows if (r.get("pass") or "").strip().upper() == "PASS")
    return passed, len(rows)


def gate_bar() -> int | None:
    """The bar `make verify` enforces, read from the Makefile so they cannot disagree."""
    if not MAKEFILE.exists():
        return None
    text = MAKEFILE.read_text()
    match = re.search(r"--fail-under\s+(\d+|\$\(BAR\))", text)
    if not match:
        return None
    if match.group(1).isdigit():
        return int(match.group(1))
    default = re.search(r"^BAR\s*\?=\s*(\d+)", text, re.M)     # --fail-under $(BAR)
    return int(default.group(1)) if default else None


def stats() -> dict[str, str]:
    meta = json.loads(META.read_text()) if META.exists() else {}
    chunks = [json.loads(l) for l in CHUNKS.read_text().splitlines() if l.strip()]
    records = [json.loads(l) for l in CLEAN.read_text().splitlines() if l.strip()]
    pages = [r.get("page_number") for r in records if r.get("page_number")]
    last_page = max(pages) if pages else 0
    questions = [json.loads(l) for l in Q30.read_text().splitlines() if l.strip()]
    digest = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
    static30 = _pass_count(ROOT / "reports" / "eval30_static_after.csv")
    final8 = _pass_count(ROOT / "reports" / "eval_final8.csv")
    bar = gate_bar()
    return {
        "RECORDS": str(len(records)),
        "CHUNKS": str(len(chunks)),
        "SECTIONS": str(len({c["section"] for c in chunks})),
        "PAGES": str(last_page),
        "AVG_CHARS": str(round(sum(len(c["text"]) for c in chunks) / max(1, len(chunks)))),
        "MAX_CHARS": str(max((len(c["text"]) for c in chunks), default=0)),
        "TABLE_CHUNKS": str(sum(1 for c in chunks if c.get("kind") == "table")),
        "SENTENCES": str(meta.get("sentences", len(chunks))),
        "DIM": str(meta.get("dim", "?")),
        "MODEL": str(meta.get("model", "?")),
        "EMBEDDER": str(meta.get("embedder", "?")),
        "SHA16": digest[:16],
        "Q30": str(len(questions)),
        "Q30_OOS": str(sum(1 for q in questions if q.get("oos"))),
        "STATIC30": f"{static30[0]}/{static30[1]}" if static30 else "?/?",
        "FINAL8": f"{final8[0]}/{final8[1]}" if final8 else "?/?",
        "GATE_BAR": f"{bar}/{static30[1]}" if (bar and static30) else "?",
    }


def render_block(s: dict[str, str]) -> str:
    rows = [f"| {label} | {_fmt(_pass_count(ROOT / path))} | `{path}` |" for label, path in SETS]
    lines = [
        START,
        "<!-- Generated by scripts/readme_stats.py. Do not edit by hand: run",
        "     `python3 scripts/readme_stats.py --write` after any rebuild. `make verify`",
        "     fails when this block and the files disagree. -->",
        "",
        "**Current build** (read from the files, not typed):",
        "",
        "| artifact | value |",
        "|---|---|",
        f"| cleaned records (`data/clean_kb.jsonl`) | {s['RECORDS']} |",
        f"| chunks (`clean/chunks.jsonl`) | {s['CHUNKS']} |",
        f"| sections · PDF pages | {s['SECTIONS']} · {s['PAGES']} |",
        f"| chunk size: average · longest | {s['AVG_CHARS']} · {s['MAX_CHARS']} characters |",
        f"| table chunks | {s['TABLE_CHUNKS']} |",
        f"| sentence vectors (`data/index/sentences.npy`) | {s['SENTENCES']} |",
        f"| embedder | `{s['MODEL']}` · {s['DIM']} dims · {s['EMBEDDER']} |",
        f"| corpus sha256 (`clean/chunks.jsonl`) | `{s['SHA16']}` |",
        "",
        "**Evaluation** - every row is a CSV in `reports/`, counted here; a row that says",
        "`missing` means the run was never recorded:",
        "",
        "| set | passed | file |",
        "|---|---|---|",
        *rows,
        "",
        f"`make verify` bar: **{s['GATE_BAR']}** on the extractive path (`eval/run_static.py",
        f"--fail-under {s['GATE_BAR'].split('/')[0]}`), from `eval/questions30.jsonl`.",
        "",
        f"The extractive path's real number is **{s['STATIC30']}**. الرقم مقيس بـgrader بيرفض الإجابات",
        "المطوّلة والمزيّفة: the fact has to stand as its own word in a sentence whose own",
        "page is an expected page, the citation has to be an expected page, and a quoted",
        "answer longer than 3x its reference sentence is not a full pass",
        "(`eval/grade_rules.py`).",
        "",
        f"**الرقم اللي يتقال للمحكم هو {s['FINAL8']} مش {s['STATIC30']}.** The question the judge",
        "asks is a new question about this file, not one of the 30 this system was tuned on, so",
        "the 8 written blind (`eval/questions_final.jsonl`, one out-of-scope trap) are the closest",
        "sample of that experience and the 30 are the development set. Report both; quote the 8.",
        "",
        END,
    ]
    return "\n".join(lines)


def _fmt(row: tuple[int, int] | None) -> str:
    return f"{row[0]}/{row[1]}" if row else "missing"


def rendered_readme(text: str, s: dict[str, str]) -> str:
    if START not in text or END not in text:
        raise SystemExit(f"README.md is missing {START} ... {END}")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    out = head + render_block(s) + tail
    for key, value in s.items():
        out = out.replace("{{" + key + "}}", value)
    return out


def rendered_baseline(text: str) -> str:
    """The frozen baseline block, rendered from the run that produced it."""
    from eval.frozen_block import apply_block  # imported here: it needs no heavy deps

    if not BASELINE.exists():
        return text
    return apply_block(text, json.loads(BASELINE.read_text()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="rewrite README.md from the files")
    ap.add_argument("--check", action="store_true", help="verify only (the default)")
    args = ap.parse_args()

    current = README.read_text()
    s = stats()
    try:
        expected = rendered_baseline(rendered_readme(current, s))
    except SystemExit as exc:
        print(f"error: {exc}")
        return 1

    if args.write:
        if expected != current:
            README.write_text(expected)
            print("README.md updated from the artifacts")
        else:
            print("README.md already matches the artifacts")
        return 0

    if expected == current:
        print(f"ok: README matches the artifacts ({s['CHUNKS']} chunks, "
              f"{s['RECORDS']} records, {s['SENTENCES']} sentence vectors)")
        return 0

    left = {k: v for k, v in s.items() if "{{" + k + "}}" in current}
    if left:
        print("unfilled tokens in README.md: " + ", ".join(sorted(left)))
    diff = list(difflib.unified_diff(current.splitlines(), expected.splitlines(),
                                     "README.md", "files", lineterm="", n=1))
    print("README.md disagrees with the files; run python3 scripts/readme_stats.py --write")
    for line in diff[:60]:
        print(line)
    return 1


if __name__ == "__main__":
    sys.exit(main())
