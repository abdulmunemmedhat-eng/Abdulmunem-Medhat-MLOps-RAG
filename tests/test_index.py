"""Every index in the repo must describe the corpus the app serves.

The extractive path reads `data/index/chunks.npy` (checked in test_vectors.py); the
LLM path reads `data/index/chunks_<provider>.jsonl` + `faiss_<provider>.bin`. When
the chunker changes and only one side is rebuilt, the two answer paths quietly
quote different text. These tests fail on that.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "clean" / "chunks.jsonl"
INDEX = ROOT / "data" / "index"
PROVIDERS = ["gemini", "sovereigneg"]


def _clean() -> list[dict]:
    return [json.loads(l) for l in CHUNKS.read_text().splitlines() if l.strip()]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_provider_index_matches_the_corpus(provider: str):
    meta_file = INDEX / f"meta_{provider}.json"
    chunks_file = INDEX / f"chunks_{provider}.jsonl"
    if not meta_file.exists() or not chunks_file.exists():
        pytest.skip(f"no committed {provider} index")
    meta = json.loads(meta_file.read_text())
    clean = _clean()
    indexed = [json.loads(l) for l in chunks_file.read_text().splitlines() if l.strip()]
    assert meta["count"] == len(clean) == len(indexed), (
        f"{provider} index holds {len(indexed)} chunks for {len(clean)} in the corpus; "
        f"rebuild with PROVIDER={provider} python3 scripts/build_index.py")
    assert [c["text"] for c in indexed] == [c["text"] for c in clean], (
        f"the {provider} index is from an older chunking; rebuild it with "
        f"PROVIDER={provider} python3 scripts/build_index.py")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_provider_vectors_match_the_index(provider: str):
    faiss = pytest.importorskip("faiss")
    meta_file = INDEX / f"meta_{provider}.json"
    bin_file = INDEX / f"faiss_{provider}.bin"
    if not meta_file.exists() or not bin_file.exists():
        pytest.skip(f"no committed {provider} index")
    meta = json.loads(meta_file.read_text())
    index = faiss.read_index(str(bin_file))
    assert index.ntotal == meta["count"]
    assert index.d == meta["dim"]
