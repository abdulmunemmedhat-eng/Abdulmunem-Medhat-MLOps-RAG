"""KNOWN LIMITATION, locked in on purpose: page 17 answers "I don't know".

Two questions the file answers on page 17 ("is advertising allowed?", "what happens if
you use AI on the quizzes?") come back as «معرفش» on the live app, because the paragraph
that answers them sits in a chunk labelled "12. Policies - Refunds" and retrieval does not
reach it. That is a retrieval defect, not the intended behaviour: the correct answer is in
the corpus. These tests make sure the app says "I don't know" instead of the worse answer
"this fact is not published", and they must be revisited when the chunker is fixed. The
fix is recorded under Known limitations in the README and is deliberately out of scope for
this pass.

A "not published" answer needs the file to mark THAT fact as unrecorded.

The failure this locks down: asked "لو حد عايز يعمل بوست إعلان عن خدماته في المجتمع،
ده مسموح؟", the deployed app answered "المعلومة دي غير منشورة في البيانات" citing page 2.
The fact is in the file (page 17). Page 2 was cited because the founding-year TODO lives
in the same chunk as the channels, so a marker about a different fact made the claim look
legitimate. Telling a reader a fact does not exist when it does is worse than "I don't know".
"""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_llm import unbacked_unpublished  # noqa: E402

INDEX = Path(__file__).resolve().parent.parent / "data" / "index"
CHUNKS = [json.loads(l) for l in
          (INDEX / "chunks_sovereigneg.jsonl").read_text().splitlines() if l.strip()]

NOT_PUBLISHED = "المعلومة دي غير منشورة في البيانات."


def _chunk(chunk_id: str) -> dict:
    return next(c for c in CHUNKS if c["chunk_id"] == chunk_id)


def _hits(*ids: str) -> list[dict]:
    return [{"chunk": _chunk(i), "score": 1.0} for i in ids]


def test_a_marker_about_another_fact_does_not_license_the_answer():
    """c004 carries the founding TODO and the channels; the question is about ads."""
    q = "لو حد عايز يعمل بوست إعلان عن خدماته في المجتمع، ده مسموح؟"
    assert unbacked_unpublished(NOT_PUBLISHED, _hits("c004"), q) is True


def test_the_founding_year_stays_unpublished():
    for q in ["سنة تأسيس المجتمع؟", "when was the community founded?"]:
        assert unbacked_unpublished(NOT_PUBLISHED, _hits("c004"), q) is False, q


def test_consultation_prices_stay_unpublished():
    q = "سعر الاستشارة كام؟"
    assert unbacked_unpublished(NOT_PUBLISHED, _hits("c055"), q) is False


def test_a_price_answer_needs_the_price_marker_not_just_any_marker():
    q = "سعر الاستشارة كام؟"
    assert unbacked_unpublished(NOT_PUBLISHED, _hits("c054"), q) is True


def test_company_service_prices_stay_unpublished():
    q = "أسعار خدمات الشركات إيه؟"
    assert unbacked_unpublished(NOT_PUBLISHED, _hits("c057"), q) is False


def test_a_normal_answer_is_left_alone():
    assert unbacked_unpublished("ممنوع الإعلان من غير إذن المنظمين.", _hits("c054"),
                                "الإعلان مسموح؟") is False


def test_no_hits_is_unbacked():
    assert unbacked_unpublished(NOT_PUBLISHED, [], "سنة تأسيس المجتمع؟") is True


# ---------------------------------------------------------------- refusal shape
def _rag():
    import json as _json
    from src.rag_llm import RagLLM
    rag = object.__new__(RagLLM)

    class _P:
        name = "sovereigneg"
        chat_model = "test-model"
    rag.provider = _P()
    return rag


def test_a_foreign_question_gets_one_line_and_the_channels():
    """«بتعملوا بيتزا؟» must not inherit the suggestions a near-topic question gets."""
    text, pages = _rag()._refusal("بتعملوا بيتزا؟", [])
    assert "كورسات مجانية" not in text and "رودمابات" not in text
    assert "hello@mlopsmena.com" in text


def test_a_near_topic_question_still_gets_the_pointers():
    text, _ = _rag()._refusal("لو عايز أتطوع في المجتمع، أعمل إيه؟", [])
    assert "كورسات مجانية" in text
