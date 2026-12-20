"""The refusal gate, tested on both sides and on the words it got wrong.

An in-scope question that the gate refuses is one failure the brief names: 26 of
the 30 questions are inside the file, 7 of the 8 are, and all 12 colloquial ones
are, so a gate that refuses them answers nothing.  An out-of-scope question that
the gate answers is the other failure: the bot makes something up about pizza.
Both sides are asserted, on the deployed extractive path.

The two questions that were refused inside the file (n02 and n07), the single
unknown word that must not refuse a question on its own, and the stemmer that
turned "languages" into "languag" get their own tests: those are the shapes the
old gate got wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.rag import EGY_FUNCTION, analyze, is_function_word, stem

ROOT = Path(__file__).resolve().parent.parent


def items(name: str) -> list[dict]:
    path = ROOT / "eval" / name
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def in_scope() -> list[dict]:
    return ([i for i in items("questions30.jsonl") if not i["oos"]]
            + [i for i in items("questions_final.jsonl") if not i["oos"]]
            + items("questions_egy12.jsonl"))


def out_of_scope() -> list[dict]:
    return ([i for i in items("questions30.jsonl") if i["oos"]]
            + [i for i in items("questions_final.jsonl") if i["oos"]]
            + items("questions_out10.jsonl"))


@pytest.fixture(scope="module")
def rag():
    """The app's own loader: static vectors, BM25 alone if they are stale."""
    from eval.run_static import build_rag

    built, error = build_rag()
    assert error is None, error
    return built


# --------------------------------------------------------------- both sides
@pytest.mark.parametrize("item", in_scope(), ids=lambda i: i["id"])
def test_an_in_scope_question_is_not_refused(rag, item):
    res = rag.answer(item["q"])
    assert not res["refused"], f"{item['id']} was refused: {item['q']}"


@pytest.mark.parametrize("item", out_of_scope(), ids=lambda i: i["id"])
def test_an_out_of_scope_question_is_refused(rag, item):
    res = rag.answer(item["q"])
    assert res["refused"], f"{item['id']} was answered: {item['q']} -> {res['answer'][:70]}"


def test_the_answer_path_reads_the_one_definition(rag):
    """The app and the eval decide through `refusal_signals`, not a second copy."""
    for question in ("مين كسب كأس العالم 2026؟",
                     "كام فيديو في كورس MLOps Practitioner؟"):
        assert rag.answer(question)["refused"] == rag.refusal_signals(analyze(question))["refuse"]


# ------------------------------------------------- the two named questions
@pytest.mark.parametrize("question", [
    "امتى لازم ألغي الاستشارة عشان الفلوس ترجع كلها؟",   # n02: functional words as content
    "What languages are the courses taught in?",          # n07: "languages" -> "languag"
])
def test_the_questions_the_old_gate_refused_inside_the_file(rag, question):
    signals = rag.refusal_signals(analyze(question))
    assert not signals["refuse"], signals
    assert not rag.answer(question)["refused"], question


# ------------------------------------------------------- one unknown word
def test_one_unknown_word_does_not_refuse_a_question(rag):
    known = "How many videos are in the MLOps Practitioner course?"
    one_stranger = "How many videos are in the MLOps Practitioner course, zorbly?"
    signals = rag.refusal_signals(analyze(one_stranger))
    assert 0.0 < signals["unknown_ratio"] < 0.5, signals["unknown_ratio"]
    assert not signals["refuse"], signals
    assert not rag.answer(one_stranger)["refused"]
    assert not rag.answer(known)["refused"]


def test_the_gate_needs_half_the_words_to_be_strangers(rag):
    """At half, the decision is the other signal's: a thin BM25 for the question's words."""
    signals = rag.refusal_signals(analyze("زوربلي كرانش في زامبوكا؟"))
    assert signals["unknown_ratio"] >= 0.5
    assert signals["refuse"]
    assert signals["mostly_unknown"]


# ------------------------------------------------------------- the words
@pytest.mark.parametrize("word,expected", [
    ("languages", "language"),   # -es only after ss/x/z/ch/sh: this is not one
    ("courses", "course"),
    ("matches", "match"),
    ("boxes", "box"),
    ("classes", "class"),
    ("watches", "watch"),
    ("taught", "teach"),         # irregular: the corpus says "teach"
])
def test_the_stemmer_does_not_invent_a_word(word, expected):
    assert stem(word) == expected


def test_the_stemmed_words_are_in_the_corpus(rag):
    for word in ("languages", "courses", "taught"):
        assert stem(word) in rag.vocab, word


def test_the_stop_lists_use_the_tokenizer_s_own_spelling():
    # «أوي» in the list, «اوي» as the token: folded once, through search_form
    assert "اوي" in EGY_FUNCTION
    assert "أوي" not in EGY_FUNCTION
    # «امتى» in the list and «امتي» as the token are the same word
    assert is_function_word("امتي")


def test_a_prefixed_filler_is_still_a_filler():
    # «وعايز» is «و» + «عايز»: a content word read without its prefix is no content
    assert is_function_word("وعايز")
    assert is_function_word("كلها")
    assert is_function_word("لازم")
    assert is_function_word("منين")
    assert not is_function_word("كابستون")


def test_the_money_word_is_content_not_a_filler(rag):
    """t03 asks about «الفلوس»: read as a filler it was dropped from the question."""
    q = analyze("الفلوس بترجع على نفس وسيلة الدفع في كام يوم؟")
    assert "الفلوس" in q.raw_terms
    assert not is_function_word("الفلوس")
