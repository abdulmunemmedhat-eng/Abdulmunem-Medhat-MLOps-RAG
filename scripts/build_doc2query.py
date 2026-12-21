"""Doc2query: write the questions each sentence answers, once, at build time.

For every sentence in the corpus the generator writes 2-3 questions a real user
would type to get that sentence, and the pairs are kept:

    data/index/doc2query.jsonl   one row per question: the question, and the
                                 sentence (and chunk, section, page) it came from
    data/index/doc2query.npy     the question vectors, fastembed e5-small

Nothing here runs at query time: the deployed app loads the vectors and matches
question against question.  The pairs are also a free evaluation set, because
every generated question has a known source sentence and page.

    python3 scripts/build_doc2query.py --generate --max-batches 25   # resumable
    python3 scripts/build_doc2query.py --embed                       # vectors
    python3 scripts/build_doc2query.py --stats

--generate skips sentences already written, so it can be stopped and restarted.
A 429 or a failed batch is counted and reported, never silently dropped: the
final stats say exactly how many questions came from how many sentences.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag import Rag  # noqa: E402
from tools_build_vectors import MODEL, register_model  # noqa: E402

OUT = ROOT / "data" / "index"
RAW = OUT / "doc2query_raw.jsonl"
FINAL = OUT / "doc2query.jsonl"
VECS = OUT / "doc2query.npy"
PROGRESS = OUT / "doc2query_progress.json"

PROMPT = """You write the search questions that a sentence answers.

You get numbered sentences from the MLOps MENA knowledge base (a community's
site, courses and YouTube channel). For each sentence write 2 or 3 questions a
real person would type to find exactly that sentence. Rules:
- Write in the sentence's own language. Arabic sentences get Egyptian colloquial
  Arabic the way a student would ask it; English sentences get English.
- Short and natural, the way someone types in a chat box. No "what does the text
  say", no quoting the sentence, no question that several sentences could answer.
- Each question must be answerable from that one sentence, and the questions
  should ask for different parts of it (the number, the name, the price, the
  date, the reason...), not three rewordings of the same thing.
- Never write the answer inside the question.

Answer with JSON only, no code fence:
{"items": [{"i": 0, "qs": ["...", "..."]}, {"i": 1, "qs": ["...", "..."]}]}
"""


def load_sentences() -> list[dict]:
    rag = Rag(use_dense=False)
    return [{"sent_idx": i, "text": s["text"], "chunk_id": s["chunk"]["chunk_id"],
             "section": s["chunk"]["section"], "page": s["chunk"]["page"],
             "is_ar": bool(re.search(r"[\u0600-\u06FF]", s["text"]))}
            for i, s in enumerate(rag.sents)]


def read_raw() -> list[dict]:
    if not RAW.exists():
        return []
    return [json.loads(l) for l in RAW.read_text().splitlines() if l.strip()]


def parse_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def generate(max_batches: int, batch: int) -> int:
    from src.providers import get_provider

    provider = get_provider()
    sents = load_sentences()
    done = {r["sent_idx"] for r in read_raw()}
    todo = [s for s in sents if s["sent_idx"] not in done]
    print(f"{len(sents)} sentences, {len(done)} already done, {len(todo)} to go "
          f"({provider.name}/{getattr(provider, 'chat_model', '?')})")
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)][:max_batches]
    added = failed = 0
    with RAW.open("a") as fh:
        for n, group in enumerate(batches, 1):
            lines = [f"[{s['sent_idx']}] {s['text']}" for s in group]
            messages = [{"role": "system", "content": PROMPT},
                        {"role": "user", "content": "\n".join(lines)}]
            payload = None
            batch_added = 0
            for attempt in range(3):
                try:
                    raw = provider.chat(messages, max_tokens=1400, temperature=0.3)
                    payload = parse_json(raw)
                    if payload and payload.get("items"):
                        break
                    payload = None
                except Exception as exc:  # noqa: BLE001 - a batch may fail; count it
                    print(f"  batch {n} attempt {attempt + 1}: {type(exc).__name__}: {str(exc)[:120]}")
                    if "429" in str(exc):
                        time.sleep(8 * (attempt + 1))
                    else:
                        time.sleep(2)
            if not payload:
                failed += 1
                print(f"  batch {n} FAILED")
                continue
            by_index = {}
            for item in payload.get("items", []):
                try:
                    by_index[int(item.get("i"))] = item.get("qs") or []
                except (TypeError, ValueError):
                    continue
            # the model is shown the sentence's own index ("[312] ..."), so it may
            # answer with either that index or the position inside the batch
            for pos, sent in enumerate(group):
                qs = by_index.get(sent["sent_idx"], by_index.get(pos, []))
                qs = [q.strip() for q in qs if isinstance(q, str) and q.strip()][:3]
                for q in qs:
                    fh.write(json.dumps({"sent_idx": sent["sent_idx"], "question": q,
                                         "chunk_id": sent["chunk_id"], "section": sent["section"],
                                         "page": sent["page"], "lang": "ar" if sent["is_ar"] else "en"},
                                        ensure_ascii=False) + "\n")
                added += len(qs)
                batch_added += len(qs)
            fh.flush()
            print(f"  batch {n}/{len(batches)}: +{batch_added} (total {added})")
    rows = read_raw()
    covered = len({r["sent_idx"] for r in rows})
    PROGRESS.write_text(json.dumps({"questions": len(rows), "sentences": covered,
                                    "failed_batches": failed, "of_sentences": len(sents)},
                                   indent=1))
    print(f"\nnow {len(rows)} questions from {covered}/{len(sents)} sentences "
          f"({failed} failed batches this run)")
    return 0


def embed() -> int:
    import numpy as np

    register_model()
    from fastembed import TextEmbedding

    rows = read_raw()
    if not rows:
        print("nothing to embed")
        return 1
    model = TextEmbedding(model_name=MODEL)
    texts = ["query: " + r["question"] for r in rows]
    vecs = np.array(list(model.embed(texts, batch_size=32)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(norms == 0, 1.0, norms)
    np.save(VECS, vecs)
    with FINAL.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"questions": len(rows), "sentences": len({r["sent_idx"] for r in rows}),
             "dim": int(vecs.shape[1])}
    print(json.dumps(stats))
    return 0


def stats() -> int:
    rows = read_raw()
    sents = load_sentences()
    covered = {r["sent_idx"] for r in rows}
    per = {}
    for r in rows:
        per[r["sent_idx"]] = per.get(r["sent_idx"], 0) + 1
    counts = sorted(per.values())
    print(f"questions: {len(rows)}")
    print(f"sentences covered: {len(covered)}/{len(sents)}")
    print(f"questions per covered sentence: min {counts[0] if counts else 0} "
          f"median {counts[len(counts) // 2] if counts else 0} max {counts[-1] if counts else 0}")
    print(f"missing sentences: {sorted(set(range(len(sents))) - covered)[:20]}")
    print(f"by language: ar {sum(1 for r in rows if r.get('lang') == 'ar')} "
          f"en {sum(1 for r in rows if r.get('lang') == 'en')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--max-batches", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    if args.generate:
        return generate(args.max_batches, args.batch)
    if args.embed:
        return embed()
    return stats()


if __name__ == "__main__":
    sys.exit(main())
