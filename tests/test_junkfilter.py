"""The junk filter keeps furniture out of the answer without eating facts.

Each test names one shape the filter is meant to drop and, next to it, the shape
that looks similar and must survive. The examples are made up on purpose: a rule
that only holds for a line somebody wrote a question about is not a rule.
"""
from __future__ import annotations

import pytest

from src.junkfilter import junk_reason
from src.rag import Rag, analyze


def chunk(section: str) -> dict:
    return {"section": section}


# --------------------------------------------------------------------- headings
@pytest.mark.parametrize("text, section", [
    ("Pricing and plans", "7. Pricing and plans"),
    ("About us / من نحن", "1. About us / من نحن"),
    ("Returns", "8. Shipping — Returns"),
    ("Heading with a note (pasted from the site)", "9. Heading with a note"),
])
def test_a_section_heading_is_not_a_candidate(text: str, section: str):
    # A heading names the topic of the passage; quoting it answers nothing.
    assert junk_reason(text, chunk(section)) == "title"


def test_a_numbered_subheading_is_filtered_too():
    # "7.1 Plans for teams" is a sub-heading the chunker left in the body. It is
    # dropped as the short phrase it is, not as the section title.
    assert junk_reason("7.1 Plans for teams", chunk("7. Pricing and plans")) is not None


@pytest.mark.parametrize("text, section", [
    ("Plans are billed monthly.", "7. Plans"),
    ("Shipping costs are listed in the table below.", "8. Shipping"),
    ("Support replies within one business day.", "10. Support"),
])
def test_a_sentence_that_merely_starts_like_the_heading_survives(text: str, section: str):
    # The line opens with the section's words but predicates something, so it is
    # a statement about the topic and not the topic's label.
    assert junk_reason(text, chunk(section)) is None


def test_a_heading_from_another_section_is_left_alone():
    # The rule compares against the chunk the line came from, so it cannot fire
    # on a page whose own heading happens to be another page's title.
    assert junk_reason("Returns", chunk("3. Warranty")) != "title"


# ------------------------------------------------------------------- navigation
@pytest.mark.parametrize("text", [
    "/start-here",
    "/ ابدأ من هنا",
    "example.org/contact",
    "see page 12",
    "انظر صفحة 12",
])
def test_a_line_that_only_points_somewhere_is_navigation(text: str):
    assert junk_reason(text, chunk("4. Resources")) == "nav"


@pytest.mark.parametrize("text", [
    "Contact the team at support@example.org for an invoice.",
    "The guide lives at example.org/guide and covers 12 tools.",
    "| /members | 4000+ | homepage |",
])
def test_a_line_that_carries_a_fact_and_a_link_survives(text: str):
    # A link inside an answer is not navigation; neither is a table row that
    # happens to hold a path in one of its cells.
    assert junk_reason(text, chunk("4. Resources")) is None


def test_a_bare_address_is_a_fact():
    assert junk_reason("support@example.org", chunk("10. Contact")) is None


# -------------------------------------------------------------------- fragments
@pytest.mark.parametrize("text", [
    "and delivery.",          # the tail of a sentence a line break cut in two
    "Shipping:",              # a label whose value sits on the next line
    "من يوم ليومين",           # two words, no verb, no number
    "the certificate.",
])
def test_a_piece_of_a_sentence_is_not_a_candidate(text: str):
    assert junk_reason(text, chunk("5. Delivery")) == "fragment"


@pytest.mark.parametrize("text", [
    "Presenter: Sara.",                 # a label and a value state a fact
    "5000 EGP",                          # a number alone can be the whole answer
    "No fees deducted.",                 # a predicate alone can be too
    "Certificates are issued in English only.",
    "Support replies within one business day.",
])
def test_a_short_line_that_states_something_survives(text: str):
    assert junk_reason(text, chunk("6. Certificates")) is None


def test_the_reason_is_reported():
    # The filter says which rule fired, so a report or a debug print can show it.
    assert junk_reason("   ", chunk("1. Anything")) == "fragment"


# ---------------------------------------------------------------- wired in place
def test_no_heading_reaches_the_candidate_list():
    """The scorer must never offer a heading as the sentence to quote."""
    rag = Rag(use_dense=False, use_static_vectors=False)   # BM25 only: no model
    q = analyze("Pricing and plans for a team")
    scored = rag.score_sentences(q)
    assert scored, "the scorer returned no candidate at all"
    for row in scored:
        assert junk_reason(row["text"], row["chunk"]) is None, (
            f"{row['text'][:80]!r} is furniture and should not be a candidate")
