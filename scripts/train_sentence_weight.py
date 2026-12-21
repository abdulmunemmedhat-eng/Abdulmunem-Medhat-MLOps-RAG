"""Train a five-feature sentence weight on generated questions, measure it on a
held-out half split by page, and write the weight file.

    python3 scripts/train_sentence_weight.py            # train, measure, write
    python3 scripts/train_sentence_weight.py --dry-run  # measure, write nothing

The training data is `data/index/doc2query.jsonl`: 821 questions written offline
for one sentence each, so every question carries its own gold sentence.  The
split is by page, never random: two questions written for sentences on the same
page stay on the same side, so the held-out half cannot be answered by a
neighbour the model has already seen.

The seven features are the ones the experiment allows and nothing else: sentence
BM25, the embedding similarity, "carries a digit", "carries a proper name",
"is a table row", the share of the question's content words the sentence carries
(a ratio), and where the sentence sits under its section heading.  Sentence
length is not a feature, and the heading is never pasted onto the sentence.

The model is a small logistic regression (Newton-Raphson on five columns, no
library), trained to say "this candidate is the sentence the question came
from".  Ranking is what matters, so the reported number is top-1 accuracy on the
held-out pages, per question type, against the deployed hand-tuned score.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.junkfilter import junk_reason  # noqa: E402
from src.rag import (WEIGHT_FEATURES, Rag, analyze, question_coverage,  # noqa: E402
                     sentence_features, weighted_score)

DOC2QUERY = ROOT / "data" / "index" / "doc2query.jsonl"
# the fitted weight is written next to the report, not into src/: this one was
# measured and discarded (reports/eval_weight.md), so the app ships no weight file
OUT = ROOT / "reports" / "sentence_weights_7.json"
REPORT = ROOT / "reports" / "sentence_weight_train.json"

# ---------------------------------------------------------------- question type
# One rule table, applied to the generated questions and to the two hand-written
# sets: the type is a property of the wording, not of the set.
TYPE_RULES = [
    ("language", r"\b(?:which|what|in what) language\b|بأي لغة|بأى لغة|أي لغة|اي لغة|أى لغة"
                 r"|لغة الكورس|لغه الكورس|بالعربي ولا بالإنجليزي"),
    ("person", r"\bwho\b|\bwhose\b|(?<!\w)مين(?!\w)|(?<!\w)مَن(?!\w)"),
    ("place", r"\bwhere\b|(?<!\w)فين(?!\w)|(?<!\w)أين(?!\w)|(?<!\w)اين(?!\w)"),
    ("time", r"\bwhen\b|\bwhat time\b|\bwhat date\b|(?<!\w)امتى(?!\w)|(?<!\w)إمتى(?!\w)|(?<!\w)متى(?!\w)"),
    ("quantity", r"\bhow many\b|\bhow much\b|(?<!\w)كام(?!\w)|(?<!\w)كم(?!\w)|(?<!\w)بكام(?!\w)"
                 r"|(?<!\w)بكم(?!\w)|قد ايه|قدإيه|أد إيه|اد ايه"),
]
TYPES = ("quantity", "person", "place", "time", "language", "general")


def question_type(question: str) -> str:
    t = question.lower()
    for name, pattern in TYPE_RULES:
        if re.search(pattern, t):
            return name
    return "general"


# ---------------------------------------------------------------- data loading
def load_rows() -> list[dict]:
    return [json.loads(l) for l in DOC2QUERY.read_text().splitlines() if l.strip()]


def split_pages(rows: list[dict]) -> tuple[set[int], set[int]]:
    """Half the pages in training, half held out, balanced by question count.

    Pages are taken largest first and handed to whichever side is smaller, so
    the two halves hold about the same number of questions and no page is in
    both.
    """
    counts: dict[int, int] = {}
    for row in rows:
        counts[row["page"]] = counts.get(row["page"], 0) + 1
    train: set[int] = set()
    test: set[int] = set()
    n_train = n_test = 0
    for page, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if n_train <= n_test:
            train.add(page)
            n_train += n
        else:
            test.add(page)
            n_test += n
    return train, test


# ---------------------------------------------------------------- features
def candidate_mask(rag: Rag) -> np.ndarray:
    """The sentences the deployed path may quote: junk filtered, no Front matter."""
    keep = np.zeros(len(rag.sents), dtype=bool)
    for i, sent in enumerate(rag.sents):
        if sent["chunk"]["section"] == "Front matter":
            continue
        if junk_reason(sent["text"], sent["chunk"]) is not None:
            continue
        keep[i] = True
    return keep


def features_for(rag: Rag, question: str, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, object]:
    """(candidate indexes, feature matrix, Query) for one question."""
    q = analyze(question)
    bm = rag.sent_bm25.scores(q.terms)
    qv = rag._query_vector(q)
    sims = (rag.sent_vecs @ qv) if qv is not None else np.zeros(len(rag.sents))
    idx = np.flatnonzero(mask)
    rows = []
    for i in idx:
        text = rag.sents[i]["text"]
        f = sentence_features(text, bm[i], float(sims[i]),
                              question_coverage(q.raw_terms, text), rag.sent_hpos[i])
        rows.append([f[name] for name in WEIGHT_FEATURES])
    return idx, np.asarray(rows, dtype=float), q


# ---------------------------------------------------------------- the model
def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3,
                 iters: int = 25) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Newton-Raphson logistic regression, class-weighted for the 1-in-350 label.

    Five columns, so the Hessian is 6x6 and the fit is exact rather than tuned.
    """
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    n, d = Z.shape
    pos = max(1.0, float(y.sum()))
    neg = max(1.0, float(n - y.sum()))
    sw = np.where(y > 0, 0.5 * n / pos, 0.5 * n / neg)  # both classes weigh n/2
    A = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(d + 1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        grad = A.T @ (sw * (p - y)) / n + l2 * np.r_[w[:-1], 0.0]
        H = (A * (sw * p * (1 - p))[:, None]).T @ A / n + l2 * np.diag(np.r_[np.ones(d), 0.0])
        step = np.linalg.solve(H + 1e-9 * np.eye(d + 1), grad)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return w[:-1], float(w[-1]), mu, sd


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="measure only, write nothing")
    args = ap.parse_args()

    rag = Rag(use_dense=False, use_static_vectors=True)
    rows = load_rows()
    print(f"{len(rows)} generated questions · {len(rag.sents)} sentences · "
          f"{len(rag.chunks)} chunks · static vectors {rag.static_vectors}")

    # the generated question has to point at the sentence it was written for
    bad = [r for r in rows
           if not (0 <= r["sent_idx"] < len(rag.sents))
           or rag.sents[r["sent_idx"]]["chunk"]["chunk_id"] != r["chunk_id"]]
    if bad:
        print(f"[warn] {len(bad)} rows do not point at their sentence; dropped")
        rows = [r for r in rows if r not in bad]

    mask = candidate_mask(rag)
    print(f"candidate sentences after the junk filter: {int(mask.sum())} of {len(rag.sents)}")

    train_pages, test_pages = split_pages(rows)
    train = [r for r in rows if r["page"] in train_pages]
    test = [r for r in rows if r["page"] in test_pages]
    print(f"split by page: train {len(train)} questions on pages {sorted(train_pages)}")
    print(f"               test  {len(test)} questions on pages {sorted(test_pages)}")

    def build(subset: list[dict]):
        Xs, ys, meta = [], [], []
        for row in subset:
            gold = row["sent_idx"]
            if not mask[gold]:
                meta.append({**row, "dropped": "gold sentence is junk or front matter"})
                continue
            idx, X, _q = features_for(rag, row["question"], mask)
            hit = np.flatnonzero(idx == gold)
            if not hit.size:
                meta.append({**row, "dropped": "gold sentence not a candidate"})
                continue
            y = np.zeros(len(idx))
            y[int(hit[0])] = 1.0
            Xs.append(X)
            ys.append(y)
            meta.append({**row, "dropped": None, "X": X, "y": y, "idx": idx,
                         "gold_row": int(hit[0])})
        return Xs, ys, meta

    Xtr, ytr, _mtr = build(train)
    Xte, yte, mte = build(test)
    print(f"usable: train {len(Xtr)} · test {len(Xte)} "
          f"(dropped {len(train) - len(Xtr)} / {len(test) - len(Xte)})")
    if not Xtr:
        print("no training questions; nothing to fit")
        return 1

    X = np.vstack(Xtr)
    y = np.concatenate(ytr)
    coef, intercept, mu, sd = fit_logistic(X, y)
    weight = {"setting": "learned-weight", "features": list(WEIGHT_FEATURES),
              "coef": [round(float(c), 6) for c in coef], "intercept": round(intercept, 6),
              "mean": [round(float(m), 6) for m in mu], "std": [round(float(s), 6) for s in sd],
              "trained_on": {"questions": len(Xtr), "pages": sorted(train_pages),
                             "features": list(WEIGHT_FEATURES), "model": "logistic (Newton)"}}
    print("weights: " + ", ".join(f"{n} {c:+.3f}" for n, c in zip(WEIGHT_FEATURES, coef))
          + f", intercept {intercept:+.3f}")

    # ---- held-out measurement: deployed score vs weighted score, per type
    per_type: dict[str, dict[str, int]] = {t: {"n": 0, "base_top1": 0, "w_top1": 0,
                                               "base_top3": 0, "w_top3": 0}
                                           for t in TYPES}
    for row in mte:
        if row["dropped"]:
            continue
        gold = row["gold_row"]
        t = question_type(row["question"])
        per_type[t]["n"] += 1
        # deployed score: score_sentences over the same candidates
        scored = rag.score_sentences(analyze(row["question"]))
        order = [e["idx"] for e in scored if e["idx"] in set(row["idx"].tolist())]
        if order and order[0] == row["idx"][gold]:
            per_type[t]["base_top1"] += 1
        if row["idx"][gold] in order[:3]:
            per_type[t]["base_top3"] += 1
        # weighted score
        wsc = np.array([weighted_score(dict(zip(WEIGHT_FEATURES, f)), weight) for f in row["X"]])
        rank = np.argsort(-wsc)
        if rank[0] == gold:
            per_type[t]["w_top1"] += 1
        if gold in rank[:3]:
            per_type[t]["w_top3"] += 1

    n = sum(v["n"] for v in per_type.values())
    b1 = sum(v["base_top1"] for v in per_type.values())
    w1 = sum(v["w_top1"] for v in per_type.values())
    print(f"\nheld-out pages, {n} questions: top-1 deployed {b1}/{n} "
          f"({100 * b1 / max(1, n):.1f}%) · weighted {w1}/{n} ({100 * w1 / max(1, n):.1f}%)")
    print(f"{'type':10s} {'n':>4s} {'base top1':>10s} {'w top1':>8s} {'gain':>6s} {'base top3':>10s} {'w top3':>8s}")
    for t in TYPES:
        v = per_type[t]
        if not v["n"]:
            continue
        print(f"{t:10s} {v['n']:4d} {v['base_top1']:10d} {v['w_top1']:8d} "
              f"{v['w_top1'] - v['base_top1']:+6d} {v['base_top3']:10d} {v['w_top3']:8d}")

    report = {"questions_total": len(rows), "candidates": int(mask.sum()),
              "split": {"train_pages": sorted(train_pages), "test_pages": sorted(test_pages),
                        "train_questions": len(Xtr), "test_questions": len(Xte)},
              "weight": weight,
              "heldout": {"n": n, "base_top1": b1, "weighted_top1": w1,
                          "base_top3": sum(v["base_top3"] for v in per_type.values()),
                          "weighted_top3": sum(v["w_top3"] for v in per_type.values()),
                          "per_type": per_type}}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if not args.dry_run:
        OUT.write_text(json.dumps(weight, indent=1, ensure_ascii=False) + "\n")
        print(f"\nwrote {OUT} and {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
