"""Build the FAISS index offline from the cleaned knowledge base.

    python3 scripts/build_index.py

Embeds every chunk with the configured provider (SovereignEG by default), writes

    index/llm/faiss.index   normalized vectors, inner product = cosine
    index/llm/chunks.jsonl  the chunks, with section and page
    index/llm/meta.json     provider, model, dimension, count, corpus hash

Runtime never loads a local model: a query is embedded through the same API.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import faiss                                     # noqa: E402
import numpy as np                               # noqa: E402

from src import chunk as chunk_mod               # noqa: E402
from src.providers import get_provider           # noqa: E402

INDEX_DIR = ROOT / "data" / "index"


def main() -> None:
    chunk_mod.build()                            # data/clean_kb.jsonl -> clean/chunks.jsonl
    chunks = [json.loads(l) for l in (ROOT / "clean" / "chunks.jsonl").read_text().splitlines() if l.strip()]
    provider = get_provider()
    texts = [c["text_index"] for c in chunks]
    vectors = provider.embed(texts)
    matrix = np.array(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    stem = provider.name
    faiss.write_index(index, str(INDEX_DIR / f"faiss_{stem}.bin"))
    (INDEX_DIR / f"chunks_{stem}.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks))
    corpus_hash = hashlib.md5(
        ("".join(c["text_index"] for c in chunks) + provider.embed_model).encode()).hexdigest()
    meta = {"provider": provider.name, "embed_model": provider.embed_model,
            "index_file": f"data/index/faiss_{stem}.bin",
            "dim": int(matrix.shape[1]), "count": len(chunks),
            "corpus_hash": corpus_hash, "built_from": "data/clean_kb.jsonl"}
    (INDEX_DIR / f"meta_{stem}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
