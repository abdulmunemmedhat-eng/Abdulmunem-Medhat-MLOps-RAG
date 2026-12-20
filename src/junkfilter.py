"""Sentence-shape junk filter for the extractive answer path.

The retriever already reaches the right page. What goes wrong is *which line of
that page* is quoted: a PDF page carries furniture that is not an answer. Three
kinds of it, and nothing else:

* the section's own heading, printed again above its paragraph;
* a navigation line - a site path, a bare link, a cross-reference to another
  page of the document;
* the half of a sentence that the PDF's line break cut off: a phrase with no
  verb and no number, a label ending in a colon, or a couple of words that
  carry no statement.

Every rule below is a statement about the *shape* of a line and about the chunk
the line came from. None of them names a fact, a topic or a word that only the
evaluation questions contain, so a rule that holds on this corpus holds on a
page nobody has written a question for yet. Where a shape is ambiguous the rule
stays silent and the line stays a candidate: a wrong line left in costs one
ranking place, a real answer dropped costs the answer.

`junk_reason(text, chunk)` returns "title", "nav", "fragment" or None, so the
reason a line was dropped is visible in a test, a report or a debug print.
"""
from __future__ import annotations

import re

from .normalize import search_form

# ------------------------------------------------------------------ numbering
# The document prints a number in front of its headings ("13. Services for
# companies", "6.1 The MLOps Practitioner Course", "2) ..."), and the sentence
# keeps it while the chunk's section title may or may not.  The number has to
# carry a mark of its own - a dot, a bracket, a colon, or a dotted form like
# 6.1 - so "2026-12-10" (a date) and "5000 فيه labs" (a price) keep their digits.
NUMBERING = re.compile(
    r"^\s*(?:[\(\[]?[0-9\u0660-\u0669]+(?:[.][0-9\u0660-\u0669]+)+\s*"
    r"|[\(\[]?[0-9\u0660-\u0669]+[\)\].:](?![0-9\u0660-\u0669])\s*)")
BULLET = re.compile(r"^\s*[-\u2013\u2014\u2022*\u00b7\u25aa\u25e6]\s+")

# The chunker joins a sub-section to its section with an em dash and a
# translation to its source with a slash ("About the community / عن المجتمع").
# Both are title separators; neither is prose.
TITLE_SEPARATORS = (" \u2014 ", " / ")

# ------------------------------------------------------------------ references
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL = re.compile(r"(?:https?://|www\.)\S+"
                 r"|\b[\w-]+\.(?:com|org|net|io|ai|dev|me|eg|so|app)\b(?:/\S*)?", re.I)
LEADING_PATH = re.compile(r"^\s*/")           # "/roadmaps", "/ أبدأ بأنهي roadmap"
PAGE_REF = re.compile(r"\b(?:p\.|page)\s*[0-9\u0660-\u0669]+"
                      r"|\bصفحة\s*[0-9\u0660-\u0669]+|\bص\.\s*[0-9\u0660-\u0669]+", re.I)
CROSS_REF = re.compile(r"\b(?:see|refer to)\b[^.;]{0,60}"
                       r"\b(?:page|section|table|row|above|below)\b|\bانظر\b", re.I)

# ------------------------------------------------------------------ verbs
# A closed list of English auxiliaries and copulas, the very common verbs that
# carry a predicate on their own, the two English inflections only a verb takes
# (-ed, -ing), and the multi-letter prefixes Egyptian and MSA verbs carry.  This
# is a *witness* test, not a parser: if it sees nothing it says "no verb", which
# is only ever used to drop a phrase that also has no number and is too short to
# be a statement.  Anything longer than a phrase is kept whatever the witness
# says, so a missing verb here can cost a junk line, never a real answer.
AUXILIARIES = {
    "is", "are", "was", "were", "be", "been", "being", "am",
    "has", "have", "had", "do", "does", "did", "done",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "need", "needs", "let", "lets", "make", "makes", "take", "takes", "get",
    "gets", "give", "gives", "run", "runs", "cost", "costs", "come", "comes",
    "go", "goes", "use", "uses", "keep", "keeps", "stay", "stays", "start",
    "starts", "end", "ends", "apply", "applies", "pay", "pays", "book", "books",
    "ask", "asks", "watch", "watches", "score", "scores", "verify", "verifies",
}
ENGLISH_INFLECTED = re.compile(r"^[a-z]{4,}(?:ed|ing)$")
ARABIC_VERB_PREFIXES = ("بي", "بت", "هي", "هت", "يت", "تت", "ست", "سن",
                        "ان", "است", "بن", "بيت")

# A phrase this short with no verb and no number is the tail of a sentence the
# PDF's line break cut in two; below two words nothing is a statement at all.
MAX_PHRASE_WORDS = 4
MIN_STATEMENT_WORDS = 2

# "Instructor: Aya Nasser Salama." is a fact written as a label and a value;
# "للتواصل العام:" is a label whose value sits on the next line.  The separator
# is what tells them apart, so a label/value line is never a fragment.
LABEL_VALUE = re.compile(r"[\w\u0600-\u06FF][^:=]{0,40}[:=]\s*\S")


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


def strip_numbering(text: str) -> str:
    """Drop the list number or bullet the document prints in front of a heading."""
    t = NUMBERING.sub("", text.strip(), count=1)
    t = BULLET.sub("", t, count=1)
    return t.strip()


def has_digit(text: str) -> bool:
    """A number is content: a price, a date, a count, a duration."""
    return bool(re.search(r"[0-9\u0660-\u0669]", text))


def has_verb(text: str) -> bool:
    """True when the line carries a word that only a predicate carries."""
    for word in re.split(r"[^\w\u0600-\u06FF]+", text.lower()):
        if not word:
            continue
        if word in AUXILIARIES:
            return True
        if ENGLISH_INFLECTED.match(word):
            return True
        if word.startswith(ARABIC_VERB_PREFIXES) and len(word) > 3:
            return True
    return False


def has_finite_verb(text: str) -> bool:
    """True when a word in the line is a predicate, not a description.

    An auxiliary, a word carrying an Egyptian or MSA verb prefix, or an -ed/-ing
    form that an auxiliary governs.  A participle on its own ("pasted",
    "mentioned") describes a noun; it does not turn a note into a statement,
    which is what the heading rule needs to know.
    """
    words = [w for w in re.split(r"[^\w\u0600-\u06FF]+", text.lower()) if w]
    for i, word in enumerate(words):
        if word in AUXILIARIES:
            return True
        if word.startswith(ARABIC_VERB_PREFIXES) and len(word) > 3:
            return True
        if ENGLISH_INFLECTED.match(word) and i and words[i - 1] in AUXILIARIES:
            return True
    return False


def _title_parts(chunk: dict) -> list[str]:
    """The section title in every form the document prints it.

    A chunk's `section` is "13. Services for companies (الخدمات للشركات)" or
    "9. YouTube channel - MLOps MENA Community — Notable recent videos": the
    heading line on the page may be the whole thing, the part before the em
    dash, or one side of the bilingual slash.  All of them are the same label.
    """
    raw = (chunk.get("section") or "").strip()
    if not raw:
        return []
    pieces = [raw]
    for sep in TITLE_SEPARATORS:
        for piece in raw.split(sep):
            pieces.append(piece)
    keys = []
    for piece in pieces:
        key = search_form(strip_numbering(piece))
        if key and key not in keys:
            keys.append(key)
    return keys


def is_section_title(text: str, chunk: dict) -> bool:
    """The line is the chunk's own heading, printed again above its text.

    A heading states the topic and no fact: quoting it answers "what is this
    page about", never "what is the price / who teaches / when is it due".
    The comparison is on the section title of the chunk the line came from, so
    it needs no list of known headings and works on a new page unchanged.
    """
    key = search_form(strip_numbering(text))
    if not key:
        return False
    # A heading line does not end like a sentence: the moment it does, it is
    # prose that happens to start with the section's words.
    ends_like_sentence = bool(re.search(r"[.!?\u061F]\s*$", text.strip()))
    for title in _title_parts(chunk):
        if key == title:
            return True
        # The page prints the heading again with a note about where the text
        # came from ("... (pasted again from the Arabic page)"): still the
        # heading, as long as what follows the title predicates nothing.
        if key.startswith(title + " "):
            rest = key[len(title) + 1:]
            if (not ends_like_sentence and len(rest.split()) <= 6
                    and not has_finite_verb(rest)):
                return True
    return False


def is_navigation(text: str) -> bool:
    """The line only says where to go: a path, a bare link, a cross-reference.

    A line that carries a fact *and* a link ("contact the Academy
    (academy.mlopsmena.com/en/contact)") is not navigation: what is left when
    the link, the page number and the punctuation are removed has to be almost
    nothing for the line to count as a reference.
    """
    t = text.strip()
    if not t:
        return False
    if LEADING_PATH.match(t):
        return True
    if EMAIL.search(t):
        return False      # an address is a fact, not a direction
    rest = URL.sub(" ", t)
    rest = PAGE_REF.sub(" ", rest)
    rest = re.sub(r"[^\w\u0600-\u06FF\s]", " ", rest)
    words = rest.split()
    if URL.search(t) or PAGE_REF.search(t):
        if len(words) <= 2:
            return True
    if CROSS_REF.search(t) and not has_digit(t) and not has_verb(t):
        return True
    return False


def is_fragment(text: str) -> bool:
    """The line is a piece of a sentence, not a sentence.

    Three shapes, all of them what a line break in the middle of a paragraph
    leaves behind: a label that ends in a colon and whose value is on the next
    line, a phrase with neither a verb nor a number, and a stub too short to
    say anything.  A number alone keeps a short line alive ("5000 EGP"), and a
    verb alone keeps it alive too ("No fees deducted."), because either one can
    be the whole answer to a question.
    """
    t = strip_numbering(text).strip()
    if not t:
        return True
    if re.search(r"[:\uFF1A]\s*$", t):
        return True
    if EMAIL.search(t):
        return False      # an address is a fact, however short the line
    words = _words(t)
    if not has_digit(t) and not LABEL_VALUE.search(t):
        if len(words) < MIN_STATEMENT_WORDS:
            return True
        if len(words) <= MAX_PHRASE_WORDS and not has_verb(t):
            return True
    return False


def junk_reason(text: str, chunk: dict) -> str | None:
    """Why this line is not an answer candidate, or None when it may be one."""
    if not text or not text.strip():
        return "fragment"
    if is_section_title(text, chunk):
        return "title"
    if is_navigation(text):
        return "nav"
    if is_fragment(text):
        return "fragment"
    return None


def is_junk(text: str, chunk: dict) -> bool:
    return junk_reason(text, chunk) is not None
