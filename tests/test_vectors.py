"""The committed vectors must belong to the committed corpus (problem 1).

`data/index/chunks.npy` and `sentences.npy` were built from an older corpus: 48
chunk vectors against 61 chunks, so the extractive path answered from BM25 alone
without saying so. The build now records the sha256 of `clean/chunks.jsonl` in
`meta.json`, and these tests fail the moment the two drift apart again.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import rag as rag_mod            # noqa: E402
from src.rag import Rag                   # noqa: E402
from src.ui import vector_banner          # noqa: E402
from tools_build_vectors import CHUNKS, META, OUT, check   # noqa: E402


def test_meta_records_the_corpus_hash():
    meta = json.loads(META.read_text())
    digest = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
    assert meta["chunks_jsonl_sha256"] == digest, "meta.json is from a different corpus"
    assert meta["chunks_jsonl_sha256_16"] == digest[:16]


def test_vector_counts_match_the_corpus():
    meta = json.loads(META.read_text())
    chunks = np.load(OUT / "chunks.npy")
    sents = np.load(OUT / "sentences.npy")
    n_chunks = sum(1 for l in CHUNKS.read_text().splitlines() if l.strip())
    rag = Rag(use_dense=False)
    assert chunks.shape[0] == n_chunks == meta["chunks"]
    assert sents.shape[0] == len(rag.sents) == meta["sentences"]
    assert chunks.shape[1] == sents.shape[1] == meta["dim"] == 384


def test_the_check_command_agrees():
    assert check() == 0


def test_the_app_loads_the_static_vectors():
    rag = Rag(use_dense=False, use_static_vectors=True)
    assert rag.static_vectors is True
    assert rag.vecs.shape[0] == len(rag.chunks)
    assert vector_banner(rag)["state"] == "ok"


def test_a_foreign_corpus_is_refused_and_reported(monkeypatch, tmp_path):
    """A rebuilt corpus with old vectors raises, and the badge says BM25 only."""
    other = tmp_path / "chunks.jsonl"
    other.write_text(json.dumps({"chunk_id": "c000", "section": "X", "page": 1, "pages": [1],
                                 "kind": "text", "text": "a different corpus",
                                 "context": "", "section_label": "", "text_index": "x",
                                 "text_norm": "x"}) + "\n")
    monkeypatch.setattr(rag_mod, "CHUNKS", other)
    with pytest.raises(ValueError, match="different corpus"):
        Rag(use_dense=False, use_static_vectors=True)

    degraded = Rag(use_dense=False, use_static_vectors=False)
    degraded.vector_error = "ValueError: precomputed vectors are from a different corpus"
    banner = vector_banner(degraded)
    assert banner["state"] == "bm25"
    assert "BM25" in banner["badge"]
    assert "tools_build_vectors.py" in banner["detail"]
