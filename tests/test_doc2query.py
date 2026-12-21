"""The doc2query artifacts belong to the committed corpus.

The generated questions are committed, so the deployed app can match question
against question without a model.  These tests keep the pairs honest: every row
points at a real sentence, and the vector file has one row per question.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROWS = ROOT / "data" / "index" / "doc2query.jsonl"
VECS = ROOT / "data" / "index" / "doc2query.npy"


def load() -> list[dict]:
    return [json.loads(l) for l in ROWS.read_text().splitlines() if l.strip()]


def test_rows_point_at_real_sentences() -> None:
    from src.rag import Rag

    rows = load()
    rag = Rag(use_dense=False)
    assert rows, "doc2query.jsonl is empty; run scripts/build_doc2query.py"
    for row in rows:
        assert 0 <= row["sent_idx"] < len(rag.sents)
        assert row["question"].strip()
        assert row["page"] == rag.sents[row["sent_idx"]]["chunk"]["page"]
    covered = len({r["sent_idx"] for r in rows})
    # a partial build is allowed (the generator may stop on a 429), but most of
    # the corpus has to be covered for the channel to mean anything
    assert covered >= 0.5 * len(rag.sents), f"only {covered}/{len(rag.sents)} sentences covered"


def test_vectors_match_rows() -> None:
    rows = load()
    vecs = np.load(VECS)
    assert vecs.shape[0] == len(rows)
    assert vecs.shape[1] == 384
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), "question vectors are not normalised"
