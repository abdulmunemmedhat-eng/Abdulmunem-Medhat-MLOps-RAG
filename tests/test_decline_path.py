"""The path that actually runs: the model declines, the extractive answer replaces it.

`app.py` asks the extractive path when the model says it does not know, and shows
that answer if the extractive path does not refuse. That is the path a reader
meets, and it was never in the gate's question sets - which is how «مين مؤسس شركة
مايكروسوفت؟» came back with the community founder's name and page 5 under it.

So every out-of-scope question in the repository's sets is run through that path
here, plus the negative founder forms, and the app's own gate is applied to what
comes out. The gate has one implementation (`src.rag_llm.final_answer_gate`) and
this test calls that one, not a copy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from run_static import build_rag  # noqa: E402
from src.rag_llm import final_answer_gate, refusal_text  # noqa: E402

SETS = ["eval/questions30.jsonl", "eval/questions_out10.jsonl", "eval/questions_final.jsonl"]
NEGATIVE_FOUNDER = ["مين مؤسس شركة مايكروسوفت؟", "مين مؤسس جوجل؟", "مين مؤسس تسلا؟",
                    "مين مؤسس شركة أبل؟"]
POSITIVE_FOUNDER = ["مين مؤسسة المجتمع؟", "who founded MLOps MENA?"]


def out_of_scope_questions() -> list[str]:
    questions = []
    for path in SETS:
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item.get("oos"):
                    questions.append(item["q"])
    assert len(questions) >= 14, len(questions)   # 4 + 10 + 1, never silently empty
    return questions


def what_the_reader_sees(rag, question: str) -> str:
    """app.py's decline path, step for step, with the model's own refusal as its answer.

    The model declines (`refusal_text`, the builder the LLM path uses), the app asks
    the extractive path, and shows that answer only when the extractive path did not
    refuse. Whatever comes out then passes the gate.
    """
    probe = rag.answer(question, mode="extractive", answer_span="window")
    if probe.get("refused"):
        return refusal_text(question)              # the model's refusal stands
    text, _state = final_answer_gate(question, probe.get("answer") or "")
    return text


def test_every_out_of_scope_question_is_refused_on_the_decline_path():
    rag, err = build_rag()
    assert err is None, err
    for q in out_of_scope_questions() + NEGATIVE_FOUNDER:
        text = what_the_reader_sees(rag, q)
        assert "hello@mlopsmena.com" in text, (q, text[:120])
        assert "آية" not in text and "Aya" not in text, (q, text[:120])
        assert "mlopsmena.com/articles" not in text, (q, text[:120])


def test_the_community_founder_passes_the_gate_unchanged():
    rag, err = build_rag()
    assert err is None, err
    for q in POSITIVE_FOUNDER:
        probe = rag.answer(q, mode="extractive", answer_span="window")
        answer = probe.get("answer") or ""
        text, state = final_answer_gate(q, answer)
        assert state == "", q
        assert text == answer, q
