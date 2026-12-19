"""Evaluate the LLM branch on a set and write a per-question table.

    python3 eval/run_llm.py questions30.jsonl reports/eval_llm_30.md

Pass definition, stated before the numbers:
  in-scope question  PASS = the expected fact appears in the answer (normalised
                     substring) AND the answer cites one of the expected pages.
  out-of-scope      PASS = the model refuses (OUT_OF_SCOPE marker) AND points at
                     the community channels.
A wrong-but-confident answer therefore fails, which is the whole point.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_set import CHANNEL_HINT, norm       # noqa: E402
from src.rag_llm import RagLLM                    # noqa: E402


def build_row(item: dict, res: dict, elapsed: float) -> dict:
    ans = res["answer"]
    if item["oos"]:
        ok = res["refused"] and any(h in ans.lower() for h in CHANNEL_HINT)
        why = ("refused with community channels" if ok else
               "refused without channels" if res["refused"] else "answered an out-of-scope question")
    elif res["refused"]:
        ok, why = False, "refused an in-scope question"
    else:
        kw_ok = any(norm(k) in norm(ans) for k in item["keywords"])
        page_ok = any(p in res["cited_pages"] for p in item["pages"])
        ok = kw_ok and page_ok
        why = ("fact and citation match" if ok else
               "fact missing" if not kw_ok else
               f"fact right, cited {res['cited_pages']} (expected {item['pages']})")
    return {"id": item["id"], "lang": item["lang"], "question": item["q"],
            "expected": item["expect"], "answer": ans.replace("\n", " / "),
            "cited_pages": res["cited_pages"], "expected_pages": item["pages"],
            "pass": "PASS" if ok else "FAIL", "why": why,
            "latency_s": round(elapsed, 1)}


def main() -> None:
    qs_path = Path(sys.argv[1])
    out_md = Path(sys.argv[2])
    items = [json.loads(l) for l in qs_path.read_text().splitlines() if l.strip()]
    rag = RagLLM()
    partial = out_md.with_suffix(".partial.jsonl")
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go")
    if todo:
        import threading
        lock = threading.Lock()
        from concurrent.futures import ThreadPoolExecutor

        def ask(item):
            started = time.time()
            try:
                res = rag.answer(item["q"], max_tokens=450)
            except Exception as exc:              # noqa: BLE001 - one failure must not end the run
                res = {"answer": f"[provider error: {type(exc).__name__}]", "refused": True,
                       "cited_pages": [], "state": "error", "sources": [], "hits": []}
            row = build_row(item, res, time.time() - started)
            with lock:
                with partial.open("a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(("PASS " if row["pass"] == "PASS" else "FAIL ") + row["id"] + " " + row["why"][:60], flush=True)
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(ask, todo))
        done = {}
        for line in partial.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    answered = [(None, None)] * 0
    rows, latencies = [], []
    for item in items:
        row = done[item["id"]]
        rows.append(row)
        latencies.append(row["latency_s"])
        continue
        ans = res["answer"]
        if item["oos"]:
            ok = res["refused"] and any(h in ans.lower() for h in CHANNEL_HINT)
            why = ("refused with community channels" if ok else
                   "refused without channels" if res["refused"] else "answered an out-of-scope question")
        elif res["refused"]:
            ok, why = False, "refused an in-scope question"
        else:
            kw_ok = any(norm(k) in norm(ans) for k in item["keywords"])
            page_ok = any(p in res["cited_pages"] for p in item["pages"])
            ok = kw_ok and page_ok
            why = ("fact and citation match" if ok else
                   "fact missing" if not kw_ok else
                   f"fact right, cited {res['cited_pages']} (expected {item['pages']})")
        rows.append({"id": item["id"], "lang": item["lang"], "question": item["q"],
                     "expected": item["expect"], "answer": ans.replace("\n", " / "),
                     "cited_pages": res["cited_pages"], "expected_pages": item["pages"],
                     "pass": "PASS" if ok else "FAIL", "why": why,
                     "latency_s": round(latencies[-1], 1)})
        print(f"{'PASS' if ok else 'FAIL'} {item['id']}: {item['q'][:50]} -> {why}")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.with_suffix(".csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n_pass = sum(1 for r in rows if r["pass"] == "PASS")
    md = [f"# LLM evaluation - {n_pass}/{len(rows)} passed", "",
          "| id | lang | question | expected | answer | cited | pass |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['lang']} | {r['question']} | {r['expected']} | "
                  f"{r['answer'][:240]} | {r['cited_pages']} (exp {r['expected_pages']}) | {r['pass']} |")
    out_md.write_text("\n".join(md) + "\n")
    summary = {"set": qs_path.name, "n": len(rows), "pass": n_pass,
               "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 1),
               "model": rag.provider.chat_model, "embed": rag.provider.embed_model}
    out_md.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"\n{n_pass}/{len(rows)} passed | avg {summary['avg_latency_s']}s -> {out_md}")


if __name__ == "__main__":
    main()
