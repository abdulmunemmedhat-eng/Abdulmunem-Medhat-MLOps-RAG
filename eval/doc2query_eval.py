"""Does the doc2query channel find the sentence a question came from?

The generated questions are a free evaluation set: every one of them knows the
sentence and the page it was written for, so a question can be run through both
dense channels and checked against that known answer.

    python3 eval/doc2query_eval.py

Two channels, same query embedding trick (no encoder at query time):

  sentence    the stored sentence vectors, query = IDF-weighted mean of the
              sentences that contain its terms (the deployed path)
  question    the generated-question vectors, query = IDF-weighted mean of the
              generated questions that contain its terms (doc2query)

Recall is reported two ways.  "self" lets a question's own vector take part in
its query vector, which is what happens at query time for a phrasing that
already exists in the index.  "held out" drops every question written for the
same sentence, so the phrasing has to generalise to a question the index has
never seen.  Page recall counts a hit anywhere on the expected page, which is
the unit the extractive grader cites.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag import Rag, analyze, tokenize  # noqa: E402


def mean_vector(vecs, idxs, weights) -> np.ndarray | None:
    if not idxs:
        return None
    acc = np.zeros(vecs.shape[1], dtype=np.float32)
    total = 0.0
    for i, w in zip(idxs, weights):
        acc += w * vecs[i]
        total += w
    if total == 0.0:
        return None
    vec = acc / total
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else None


def main() -> int:
    rag = Rag(use_dense=False, use_static_vectors=True, doc2query=True)
    rows = rag.q2q_rows
    idf = rag.bm25.idf
    stat = {k: {"n": 0, "sent": 0, "page": 0, "qsent": 0, "qpage": 0,
                "hsent": 0, "hpage": 0, "hpage_only": 0} for k in ("all", "ar", "en")}
    sent_page = [s["chunk"]["page"] for s in rag.sents]
    for row in rows:
        q = analyze(row["question"])
        target = row["sent_idx"]
        page = sent_page[target]
        lang = row.get("lang", "en")
        weights = [idf.get(t, 1.0) for t in q.terms]
        # sentence channel
        s_idx = [i for t in q.terms for i in rag.term_sents.get(t, [])]
        s_w = [w for t in q.terms for _ in rag.term_sents.get(t, []) for w in [idf.get(t, 1.0)]]
        qv = mean_vector(rag.sent_vecs, s_idx, s_w)
        hit_sent = hit_page = False
        if qv is not None:
            sims = rag.sent_vecs @ qv
            top = int(np.argmax(sims))
            hit_sent = top == target
            hit_page = sent_page[top] == page
        # question channel, as the app runs it
        q_idx = [i for t in q.terms for i in rag.q2q_term_idx.get(t, [])]
        q_w = [w for t in q.terms for _ in rag.q2q_term_idx.get(t, []) for w in [idf.get(t, 1.0)]]
        qv2 = mean_vector(rag.q2q_vecs, q_idx, q_w)
        qsent = qpage = False
        if qv2 is not None:
            sims2 = rag.q2q_vecs @ qv2
            top_q = int(np.argmax(sims2))
            qsent = rag.q2q_rows[top_q]["sent_idx"] == target
            qpage = sent_page[rag.q2q_rows[top_q]["sent_idx"]] == page
        # question channel with every question of the target sentence held out
        keep = [(i, w) for i, w in zip(q_idx, q_w) if rag.q2q_rows[i]["sent_idx"] != target]
        qv3 = mean_vector(rag.q2q_vecs, [i for i, _ in keep], [w for _, w in keep])
        hsent = hpage = hpage_only = False
        if qv3 is not None:
            sims3 = rag.q2q_vecs @ qv3
            top_q = int(np.argmax(sims3))
            if True:
                hsent = rag.q2q_rows[top_q]["sent_idx"] == target
                hpage = sent_page[rag.q2q_rows[top_q]["sent_idx"]] == page
                # the right page found through a different sentence on it
                hpage_only = hpage and not hsent
        for key in ("all", lang):
            st = stat[key]
            st["n"] += 1
            st["sent"] += hit_sent
            st["page"] += hit_page
            st["qsent"] += qsent
            st["qpage"] += qpage
            st["hsent"] += hsent
            st["hpage"] += hpage
            st["hpage_only"] += hpage_only
    print(f"{len(rows)} generated questions over {len({r['sent_idx'] for r in rows})} sentences")
    for key in ("all", "ar", "en"):
        st = stat[key]
        n = max(1, st["n"])
        print(f"{key:3s} n={st['n']:4d} | sentence channel: sent {st['sent']/n:.3f} page {st['page']/n:.3f} "
              f"| question channel: sent {st['qsent']/n:.3f} page {st['qpage']/n:.3f} "
              f"| held out: sent {st['hsent']/n:.3f} page {st['hpage']/n:.3f}")
    out = ROOT / "reports" / "doc2query_eval.json"
    out.write_text(json.dumps(stat, indent=1))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
