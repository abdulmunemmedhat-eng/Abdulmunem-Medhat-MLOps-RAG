"""Precompute the vectors the deployed app needs (run locally, once).

The Streamlit app must start fast on a free CPU host and must not download a
model at runtime, so the embeddings are computed here and committed:

    data/index/chunks.npy     61 x 384   chunk embeddings
    data/index/sentences.npy  ~380 x 384 sentence embeddings
    data/index/meta.json      model, dim, counts, and the sha256 of the corpus

The encoder is fastembed (ONNX Runtime, no torch, no GPU, no API key). It runs
here and only here: at query time a question is placed in the same space by
averaging the vectors of the sentences that contain its terms, so the deployed
app needs nothing but numpy.

    python3 tools_build_vectors.py            # rebuild chunks + vectors + meta
    python3 tools_build_vectors.py --check    # verify only, change nothing

`--check` exits 1 when the committed vectors do not belong to the committed
corpus. `tests/test_vectors.py` asserts the same thing in `make verify`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "index"
CHUNKS = ROOT / "clean" / "chunks.jsonl"
META = OUT / "meta.json"
MODEL = "intfloat/multilingual-e5-small"


def corpus_sha256() -> str:
    return hashlib.sha256(CHUNKS.read_bytes()).hexdigest()


def check() -> int:
    """Do the committed vectors still describe the committed corpus?"""
    from src.rag import Rag

    meta = json.loads(META.read_text()) if META.exists() else {}
    want = corpus_sha256()
    problems = []
    if meta.get("chunks_jsonl_sha256") != want:
        problems.append(f"meta.json sha256 {meta.get('chunks_jsonl_sha256')} != corpus {want}")
    if meta.get("chunks_jsonl_sha256_16") != want[:16]:
        problems.append("meta.json sha256_16 prefix does not match the corpus")
    if not (OUT / "chunks.npy").exists() or not (OUT / "sentences.npy").exists():
        print("STALE: data/index/chunks.npy or sentences.npy is missing; "
              "run python3 tools_build_vectors.py")
        return 1
    chunks = np.load(OUT / "chunks.npy")
    sents = np.load(OUT / "sentences.npy")
    n_chunks = sum(1 for l in CHUNKS.read_text().splitlines() if l.strip())
    rag = Rag(use_dense=False)                      # the same chunk/sentence split the app builds
    if chunks.shape[0] != n_chunks or meta.get("chunks") != n_chunks:
        problems.append(f"chunks.npy holds {chunks.shape[0]} vectors for {n_chunks} chunks")
    if sents.shape[0] != len(rag.sents) or meta.get("sentences") != len(rag.sents):
        problems.append(f"sentences.npy holds {sents.shape[0]} vectors for {len(rag.sents)} sentences")
    if chunks.shape[1] != meta.get("dim") or sents.shape[1] != meta.get("dim"):
        problems.append("vector width does not match meta.json dim")
    for problem in problems:
        print(f"STALE: {problem}")
    if not problems:
        print(f"ok: {chunks.shape[0]} chunk vectors, {sents.shape[0]} sentence vectors, "
              f"sha256 {want[:16]}")
    return 1 if problems else 0


def register_model() -> None:
    """Teach fastembed the e5-small ONNX build from the Hub.

    fastembed ships a short list of models and multilingual-e5-small is not on
    it, so the same weights are registered explicitly: mean pooling over the
    token states and L2 normalisation, which is what e5 expects on both sides.
    """
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    known = {m["model"] for m in TextEmbedding.list_supported_models()}
    if MODEL in known:
        return
    TextEmbedding.add_custom_model(
        model=MODEL, pooling=PoolingType.MEAN, normalization=True,
        sources=ModelSource(hf="Xenova/multilingual-e5-small"),
        dim=384, model_file="onnx/model.onnx",
        description="multilingual e5 small, ONNX build (mean pooling)",
        license="MIT", size_in_gb=0.12)


def build() -> dict:
    from fastembed import TextEmbedding

    from src import chunk as chunk_mod
    from src.rag import Rag

    register_model()

    chunk_mod.build()                               # data/clean_kb.jsonl -> clean/chunks.jsonl
    rag = Rag(use_dense=False)                      # the app's own chunk and sentence split
    texts = ["passage: " + c.get("text_index", c["text"]) for c in rag.chunks]
    sents = ["passage: " + s["text"] for s in rag.sents]

    model = TextEmbedding(model_name=MODEL)
    def encode(batch: list[str]) -> np.ndarray:
        vecs = np.array(list(model.embed(batch, batch_size=16)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1.0, norms)

    OUT.mkdir(parents=True, exist_ok=True)
    chunk_vecs = encode(texts)
    sent_vecs = encode(sents)
    np.save(OUT / "chunks.npy", chunk_vecs)
    np.save(OUT / "sentences.npy", sent_vecs)
    digest = corpus_sha256()
    meta = {"model": MODEL, "embedder": "fastembed (onnxruntime, no torch)",
            "dim": int(chunk_vecs.shape[1]), "chunks": int(chunk_vecs.shape[0]),
            "sentences": int(sent_vecs.shape[0]),
            "chunks_jsonl_sha256": digest, "chunks_jsonl_sha256_16": digest[:16]}
    META.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify the committed vectors, change nothing")
    args = ap.parse_args()
    if args.check:
        return check()
    build()
    return check()


if __name__ == "__main__":
    sys.exit(main())
