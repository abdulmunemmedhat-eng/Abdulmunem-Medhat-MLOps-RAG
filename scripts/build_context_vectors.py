"""Sentence vectors for the context experiment (eval only, run locally once).

The ranking experiment gives every sentence the context it carries in the
document - the chunk title, the section label and, for a table row, its column
headers - and asks whether that context finds the right sentence.  The context
has to reach the dense channel as well as the lexical one, so this script
embeds the same sentences with their context in front:

    data/index/sentences_ctx.npy   421 x 384
    data/index/meta_ctx.json       the corpus hash this build belongs to

Same encoder, same weights and same prefixes as data/index/sentences.npy
(fastembed, e5-small, ONNX): the experiment changes the text, not the model.
The deployed app never reads these files; `Rag(..., rank_context=True)` does.

    python3 scripts/build_context_vectors.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag import Rag  # noqa: E402
from tools_build_vectors import MODEL, register_model  # noqa: E402

OUT = ROOT / "data" / "index"
CHUNKS = ROOT / "clean" / "chunks.jsonl"


def main() -> int:
    from fastembed import TextEmbedding

    register_model()
    rag = Rag(use_dense=False, rank_context=True)   # the app's own sentence split
    texts = ["passage: " + t for t in rag.rank_text]
    model = TextEmbedding(model_name=MODEL)
    vecs = np.array(list(model.embed(texts, batch_size=16)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(norms == 0, 1.0, norms)
    np.save(OUT / "sentences_ctx.npy", vecs)
    digest = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
    meta = {"model": MODEL, "dim": int(vecs.shape[1]), "sentences": int(vecs.shape[0]),
            "scheme": "section + section_label + table column headers, then the sentence",
            "chunks_jsonl_sha256": digest}
    (OUT / "meta_ctx.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    print("example:", rag.rank_text[0][:220])
    return 0


if __name__ == "__main__":
    sys.exit(main())
