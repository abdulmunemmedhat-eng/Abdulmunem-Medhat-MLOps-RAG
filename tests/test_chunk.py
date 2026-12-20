"""The chunker's promise about the FAQ: a question never leaves its answer.

Problem 17: `src/chunk.py` split a section into lines, so the FAQ's question line
and its answer line were separate units and could land in different chunks - a
retrieval that found "Q: Do I need an ML background?" had no answer to quote.
These tests fail if that ever comes back.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import chunk as chunk_mod
from src.chunk import A_LINE, Q_LINE, chunk_text, logical_units

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "clean" / "chunks.jsonl"
CLEAN = ROOT / "data" / "clean_kb.jsonl"


def _faq_text() -> str:
    records = [json.loads(l) for l in CLEAN.read_text().splitlines() if l.strip()]
    faq = [r for r in records if r.get("kind") == "faq"]
    assert faq, "no faq record in data/clean_kb.jsonl"
    return "\n".join(r["text"] for r in faq)


def _unanswered_questions(text: str) -> list[str]:
    """Question lines with no answer line under them, in one piece of text."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    problems = []
    for i, line in enumerate(lines):
        if not Q_LINE.match(line):
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if nxt is None:
            problems.append(f"chunk ends with a question: {line[:70]}")
        elif not A_LINE.match(nxt):
            problems.append(f"question without its answer: {line[:70]}")
    return problems


def test_qa_pair_is_one_unit():
    """A Q line and its A lines come out of the splitter as a single unit."""
    units = logical_units(_faq_text())
    pairs = [u for u in units if Q_LINE.match(u.split("\n")[0])]
    assert pairs, "the FAQ produced no Q/A units"
    for unit in pairs:
        assert "\n" in unit, f"a question was split from its answer: {unit[:70]}"
        assert A_LINE.match(unit.split("\n")[1]), f"no answer under: {unit[:70]}"


def test_oversized_qa_unit_is_split_inside_the_answer():
    """A pair over the limit is cut at a sentence break, with the question repeated."""
    question = "Q: Do I need an ML background?"
    answer = " ".join(["Not for the community or the roadmaps."] * 40)
    unit = f"{question}\nA: {answer}"
    assert len(unit) > chunk_mod.MAX_CHARS

    pieces = chunk_text(unit)
    assert len(pieces) > 1, "an oversized Q/A unit was left in one piece"
    for piece in pieces:
        assert piece.startswith(question), "a piece lost the question line"
        assert _unanswered_questions(piece) == [], piece[:120]
        assert len(piece) <= chunk_mod.MAX_CHARS, "a piece is over the chunk limit"
    # nothing was dropped: every sentence of the answer survives
    joined = " ".join(pieces)
    assert joined.count("Not for the community or the roadmaps.") == 40


def test_no_chunk_holds_a_question_without_its_answer():
    """The built corpus: every Q line in every chunk is followed by an A line."""
    if not CHUNKS.exists():
        pytest.skip("clean/chunks.jsonl is not built")
    chunks = [json.loads(l) for l in CHUNKS.read_text().splitlines() if l.strip()]
    problems = []
    for chunk in chunks:
        for problem in _unanswered_questions(chunk["text"]):
            problems.append(f"{chunk['chunk_id']} ({chunk['section']}): {problem}")
    assert not problems, "unanswered questions in the chunk set:\n" + "\n".join(problems)


def test_the_faq_question_about_background_keeps_its_answer():
    """The reported case, end to end: the background question is answerable."""
    if not CHUNKS.exists():
        pytest.skip("clean/chunks.jsonl is not built")
    chunks = [json.loads(l) for l in CHUNKS.read_text().splitlines() if l.strip()]
    holders = [c for c in chunks if "Do I need an ML background?" in c["text"]]
    assert holders, "the background question is in no chunk"
    for chunk in holders:
        assert "Basic MLOps Engineer Roadmap starts from programming fundamentals" in chunk["text"], \
            f"{chunk['chunk_id']} has the question but not its answer"
