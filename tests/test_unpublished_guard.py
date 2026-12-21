"""A "not published" answer needs a passage that actually says so.

The failure this locks down: asked "لو حد عايز يعمل بوست إعلان عن خدماته في المجتمع،
ده مسموح؟", the deployed app answered "المعلومة دي غير منشورة في البيانات" and cited a
page that says no such thing. The fact is in the file (page 17). Telling a reader a
fact does not exist when it does is worse than saying "I don't know".
"""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_llm import unbacked_unpublished, UNPUBLISHED_MARK  # noqa: E402

INDEX = Path(__file__).resolve().parent.parent / "data" / "index"
CHUNKS = [json.loads(l) for l in
          (INDEX / "chunks_sovereigneg.jsonl").read_text().splitlines() if l.strip()]


def _chunk(chunk_id: str) -> dict:
    return next(c for c in CHUNKS if c["chunk_id"] == chunk_id)


def _founding_chunk() -> dict:
    return next(c for c in CHUNKS
                if "Founding year" in c["text"] and "TODO" in c["text"])


NOT_PUBLISHED = "المعلومة دي غير منشورة في البيانات."


def test_unbacked_not_published_is_caught():
    hits = [{"chunk": _chunk("c054"), "score": 1.0}]     # page 17 conduct, no marker
    assert unbacked_unpublished(NOT_PUBLISHED, hits) is True


def test_the_founding_year_stays_unpublished():
    """The file really does mark the founding year as unrecorded."""
    hits = [{"chunk": _founding_chunk(), "score": 1.0}]
    assert UNPUBLISHED_MARK.search(hits[0]["chunk"]["text"]), "the founding chunk lost its TODO"
    assert unbacked_unpublished(NOT_PUBLISHED, hits) is False


def test_a_normal_answer_is_left_alone():
    hits = [{"chunk": _chunk("c054"), "score": 1.0}]
    assert unbacked_unpublished("ممنوع الإعلان من غير إذن المنظمين.", hits) is False


def test_no_hits_is_unbacked():
    assert unbacked_unpublished(NOT_PUBLISHED, []) is True
