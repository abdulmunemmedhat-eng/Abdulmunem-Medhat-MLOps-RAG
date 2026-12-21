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
    for q in ["مين مؤسس المجتمع", "who founded the community?",
              "مين مؤسسة مجتمع MLOps MENA؟"]:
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


def test_a_founder_question_about_something_else_is_not_answered():
    """«مين مؤسسة البيتزا؟» was answered with the community's founder's name."""
    rag = _rag()
    for q in ["مين مؤسسة البيتزا؟", "مين مؤسس مطعم البيتزا؟", "who founded Domino's?",
              "Who is the founder?"]:   # no community word: left to the model, not pinned
        assert rag._founder_answer(q) is None, q


def test_the_community_founder_still_works():
    for q in ["مين مؤسسة المجتمع؟", "who founded the community?"]:
        assert _rag()._founder_answer(q) is not None, q


def test_founder_rule_on_other_organisations():
    """The scope check, asked both ways."""
    rag = _rag()
    for q in ["مين مؤسس جوجل؟", "مين مؤسس تسلا؟", "مين صاحب الشركة؟"]:
        assert rag._founder_answer(q) is None, q
    for q in ["مين اللي أسس المجتمع؟", "who founded MLOps MENA?"]:
        assert rag._founder_answer(q) is not None, q


def test_a_foreign_founder_question_is_refused_on_every_path():
    """The scope check is on the question, so it holds whichever path answered.

    «مين مؤسس شركة مايكروسوفت؟» came back as "المؤسسة: م. آية ناصر سلامة" with
    page 5 under it: the model declined, the app replaced the decline with the
    extractive answer, and that path has no community check of its own.
    """
    from src.rag_llm import foreign_founder_question, final_answer_gate, refusal_text
    for q in ["مين مؤسس شركة مايكروسوفت؟", "مين مؤسس جوجل؟", "مين مؤسسة البيتزا؟",
              "مين مؤسس شركة أبل؟", "who founded Microsoft?"]:
        assert foreign_founder_question(q), q
        text, state = final_answer_gate(q, "المؤسسة: آية ناصر سلامة [Team — page 5]")
        assert state == "out_of_scope", q
        assert text == refusal_text(q), q
        assert "hello@mlopsmena.com" in text, q
        assert "آية" not in text and "Aya" not in text, q
    for q in ["مين مؤسسة المجتمع؟", "who founded the community?",
              "who founded MLOps MENA?", "مين اللي أسس المجتمع؟", "سنة تأسيس المجتمع؟"]:
        assert not foreign_founder_question(q), q
        text, state = final_answer_gate(q, "answer")
        assert (text, state) == ("answer", ""), q
