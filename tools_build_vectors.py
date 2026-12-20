"""Precompute the vectors the deployed app needs (run locally, once).

The Streamlit app must start fast on a free CPU host and must not download a
model at runtime, so the embeddings are computed here and committed:
  data/index/chunks.npy     58 x 384   chunk embeddings
  data/index/sentences.npy  303 x 384  sentence embeddings
A query is placed in the same space at runtime by averaging the vectors of the
sentences that contain its terms (no encoder needed).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.rag import Rag

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "index"


def main() -> None:
    rag = Rag(use_dense=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "chunks.npy", rag.vecs.astype(np.float32))
    np.save(OUT / "sentences.npy", rag.sent_vecs.astype(np.float32))
    digest = hashlib.sha256((ROOT / "clean" / "chunks.jsonl").read_bytes()).hexdigest()[:16]
    meta = {"model": "intfloat/multilingual-e5-small", "dim": int(rag.vecs.shape[1]),
            "chunks": int(rag.vecs.shape[0]), "sentences": int(rag.sent_vecs.shape[0]),
            "chunks_jsonl_sha256_16": digest}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
