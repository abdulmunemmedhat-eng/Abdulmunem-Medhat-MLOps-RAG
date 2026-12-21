"""The founder question is answered from the team table, not from retrieval luck.

The failure this locks down: asked "مين مؤسسة المجتمع؟", the deployed app answered
"المعلومة دي غير منشورة في البيانات" because the passage that came back was the one
marking the CO-founder as unrecorded, while the row naming the founder never arrived.
"""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_llm import RagLLM  # noqa: E402

INDEX = Path(__file__).resolve().parent.parent / "data" / "index"


class _Provider:
    name = "sovereigneg"
    chat_model = "test-model"


def _rag() -> RagLLM:
    """A RagLLM with the real corpus but no provider call behind it."""
    rag = object.__new__(RagLLM)
    rag.provider = _Provider()
    rag.chunks = [json.loads(l) for l in
                  (INDEX / "chunks_sovereigneg.jsonl").read_text().splitlines() if l.strip()]
    return rag


def test_founder_is_named_from_the_team_row():
    res = _rag()._founder_answer("مين مؤسسة المجتمع؟")
    assert res is not None
    assert "آية سلامة ناصر" in res["answer"]
    assert res["cited_pages"] == [5]
    assert res["refused"] is False
    assert res["state"] == "answered"


def test_english_and_short_forms():
    rag = _rag()
    for q in ["مين مؤسس المجتمع", "who founded the community?", "Who is the founder?"]:
        res = rag._founder_answer(q)
        assert res is not None, q
        assert "آية سلامة ناصر" in res["answer"], q


def test_the_founding_year_is_not_hijacked():
    """The year is answered by the unpublished-founding path, not by the founder row."""
    assert _rag()._founder_answer("سنة تأسيس المجتمع؟") is None
    assert _rag()._founder_answer("the community was founded when?") is None


def test_other_team_questions_are_left_alone():
    rag = _rag()
    for q in ["مين قائدة فريق البحث؟", "مين أعضاء فريق البحث؟", "إيه أقسام المجتمع؟"]:
        assert rag._founder_answer(q) is None, q


def test_no_cofounder_row_is_mistaken_for_the_founder():
    res = _rag()._founder_answer("مين مؤسس المجتمع؟")
    assert res is not None
    assert "Basem" not in res["answer"]
