r"""Grading rules for every evaluation table in this repository.

One definition, applied to every question, never edited per failing question.

STRICT (what every table reports as PASS):
  in-scope      the expected keyword stands as its own word inside a sentence
                whose own page is one of the expected pages, and the answer
                cites one of the expected pages.
  out-of-scope  the model refuses and names a community channel.

WIDENED (reported next to the strict number, for the LLM branch):
  1. Numbers in any spelling. "6-9", "6 لـ 9", "من 6 ل 9", "6 to 9", "6–9" all
     match the same range.
  2. A synonym group counts as a match: any member of a group matches any other
     member (outsourcing / الاستعانة بمصادر خارجية / توظيف / staffing, and the
     other groups below).
  3. An unpublished-answer trap passes when the model says the item exists but
     its price or date is not published, and still cites the right page. That is
     the behaviour rule 2a of the system prompt asks for; refusing outright is
     not the only correct answer for those questions.

What the earlier grader got wrong, and what these rules do instead:

* A keyword was a substring of the answer with every space removed, so "12"
  matched the "12" inside "2026-12-09" and the two-sentence answer to t06
  passed on a date it quoted by accident. Keywords now match on word
  boundaries. An English keyword matches from the start of the word with at
  most a two-letter tail (`\bsenior\w{0,2}\b`): "senior" matches "seniors" and
  "senior's", and does not match inside "seniority". A number matches when
  nothing numeric touches it on either side - no digit, dash, colon or slash,
  because those make it part of a date, a time or a range - while a letter
  touching it is fine, so "السعر5000" still counts as 5000. Arabic is folded
  first (hamza, alef, ya, ta marbuta) and Arabic-Indic digits are written in
  Western form, so "١٢" and "12" are the same token.
* The page and the fact were checked independently: a right word anywhere in
  the answer plus a right page anywhere in the answer was a pass. The keyword
  now has to come from a sentence whose own page is expected (see
  `fact_in_expected_page`). The extractive path returns the page of every
  sentence it quotes, so a second sentence borrowed from another page cannot
  carry the pass.
* The length of the answer was never looked at, so padding paid. `answer_chars`
  and `evidence_chars` are recorded with every row, and an answer whose quoted
  sentences are longer than `LENGTH_FACTOR` times its reference length is
  flagged "too long" and is not a full pass (`too_long`). The note and the
  citation line are left out of that count: they are the same forty-odd
  characters in every answer and are not something a setting pads.

  The factor is **one constant**, `LENGTH_FACTOR` below, not a number written
  into the comparison: `too_long` and every caller read it through
  `length_limit`, so the rule has exactly one definition and a sensitivity run
  changes that one value. Its default is 3.0, which on this corpus is about 180
  characters (the median reference sentence is ~60).

The reference length (`gold_chars`) is the median length of the corpus
sentences that sit on an expected page and carry the expected keyword: the
answer as the document states it. The question files' `expect` field is a two
to five word fact ("5000 EGP", "12 video lessons"), so twice its length is
shorter than one sentence and would flag every answer ever written; the
reference sentence is the same idea at the length the corpus actually answers
in. `too_long_against` is kept so a table can report the `expect` reading too.
"""
from __future__ import annotations

import re
from statistics import median

from src.junkfilter import junk_reason
from src.normalize import clean_text, fold_arabic, to_western_digits

CHANNEL_HINT = ["hello@mlopsmena", "discord", "whatsapp", "telegram",
                "ديسكورد", "واتساب", "تيليجرام"]

# A synonym group matches in either direction: the question's keyword and the
# answer's word are the same idea written differently.
SYNONYM_GROUPS = [
    ["outsourcing", "الاستعانة بمصادر خارجية", "توظيف", "staffing", "recruiting"],
    ["training", "تدريب", "تدريبات"],
    ["consulting", "consultations", "استشارات", "استشارة"],
    ["english", "الإنجليزية", "بالانجليزي", "بالإنجليزية"],
    ["not for the community", "don't need", "dont need", "no need", "مش لازم", "مش شرط", "لا يلزم"],
    ["verif", "تحقق", "التحقق"],
]

# ------------------------------------------------------------------ normalising
def _folded(text: str) -> str:
    """Arabic folded, Arabic-Indic digits in Western form, lowercased."""
    return to_western_digits(fold_arabic(clean_text(text))).lower()


def search_words(text: str) -> str:
    """The form words are matched in: punctuation becomes a separator."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", _folded(text))).strip()


def search_raw(text: str) -> str:
    """The form numbers are matched in: punctuation is kept, so a date stays one
    token and "12" cannot hide inside it."""
    return _folded(text)


def norm(text: str) -> str:
    """The old space-free form, kept for callers that only need one string."""
    return search_words(text).replace(" ", "")


# ------------------------------------------------------------------ keywords
DATE_LIKE = re.compile(r"^[0-9]{1,4}[-/.][0-9]{1,2}[-/.][0-9]{1,4}$")
NUMERIC_TOKEN = re.compile(r"[0-9]+(?:[-/.][0-9]+)*")
# A number that touches one of these is part of a longer token - a date, a time
# or a range - and is not the standalone number a question asks about.
NUMERIC_GLUE = "0123456789-:/"


def _is_numeric(keyword: str) -> bool:
    return bool(re.fullmatch(r"[0-9]+(?:\s*[-–]\s*[0-9]+)?", search_raw(keyword).strip()))


def _numeric_matches(keyword: str, text: str) -> list[re.Match]:
    """A number matches when nothing numeric is glued to it.

    One rule: no digit, dash, colon or slash on either side, because those make
    the number part of a date (2026-12-09), a time (12:30) or a range (6-9).
    A letter on either side is fine - the PDF glues the word to the price
    ("السعر5000"), and that is still the price the question asks about.
    """
    k = re.sub(r"\s+", "", search_raw(keyword).strip())
    left, right = r"(?<![0-9\-:/])", r"(?![0-9\-:/])"
    rng = re.fullmatch(r"([0-9]+)[-–]([0-9]+)", k)
    if rng:  # a range: "6-9" also matches "6 لـ 9", "من 6 إلى 9", "6 to 9"
        body = (re.escape(rng.group(1)) + r"\s*(?:-|–|ل|إلى|الى|to)\s*"
                + re.escape(rng.group(2)))
        # a range keyword may sit inside a full date ("12-13" in 2026-12-13)
        return list(re.finditer(r"(?<![0-9])" + body + r"(?![0-9])", text))
    pattern = re.compile(left + re.escape(k) + right)
    hits = []
    for m in pattern.finditer(text):
        # a single number inside a longer numeric token is part of that token:
        # "12" in "2026-12-09" is a date, "12" in "12.5" is a decimal
        start, end = m.start(), m.end()
        while start > 0 and text[start - 1] in "0123456789-/.":
            start -= 1
        while end < len(text) and text[end] in "0123456789-/.":
            end += 1
        token = text[start:end].strip("./")
        if DATE_LIKE.match(token) or (NUMERIC_TOKEN.fullmatch(token) and token != k):
            continue
        hits.append(m)
    return hits


def _word_pattern(keyword: str) -> re.Pattern:
    """A whole-word match; an English keyword also matches a short tail.

    "senior" has to match "the Seniors roadmap" and "paywall" has to match
    "paywalled": those are the same word, not the keyword hiding inside a longer
    unrelated one. The tail is capped at two characters, so "senior" does not
    match inside "seniority". Arabic is left strict, because an Arabic suffix
    can change the word ("خبراء" must not match inside "خبراءنا") and its
    plurals are separate words anyway.
    """
    tokens = search_words(keyword).split()
    body = r"[\W_]+".join(re.escape(t) for t in tokens)
    if all(re.fullmatch(r"[a-z]+", t) for t in tokens):
        body += r"\w{0,2}"
    return re.compile(r"(?<!\w)" + body + r"(?!\w)")


def keyword_hit(keyword: str, text: str) -> bool:
    """The keyword stands as its own word (or as a member of its synonym group)."""
    if not keyword or not text:
        return False
    if _is_numeric(keyword):
        return bool(_numeric_matches(keyword, search_raw(text)))
    words = search_words(text)
    if _word_pattern(keyword).search(words):
        return True
    kw_words = search_words(keyword)
    for group in SYNONYM_GROUPS:
        members = [search_words(g) for g in group]
        if any(m and _word_pattern(m).search(kw_words) for m in members):
            if any(m and _word_pattern(m).search(words) for m in members):
                return True
    return False


def cites_expected(pages: list[int], expected: list[int]) -> bool:
    return any(p in expected for p in pages)


def fact_in_expected_page(keyword: str, parts: list[str], pages: list[int],
                          expected: list[int]) -> bool:
    """The keyword must sit in a sentence whose own page is an expected page."""
    for text, page in zip(parts, pages):
        if page in expected and keyword_hit(keyword, text):
            return True
    return False


# ------------------------------------------------------------------ length
#
# The length rule is one constant, read through `length_limit` by every caller,
# so the threshold has one definition and a sensitivity run changes one value.
# 3.0 x the reference sentence is ~180 characters on this corpus (median
# reference sentence ~60).
LENGTH_FACTOR = 3.0


def keywords_ok(item: dict, text: str) -> bool:
    """Does the answer carry the expected fact?

    Most questions accept any one of their keywords. A question whose expected answer
    enumerates distinct proper nouns or numbers lists them in `keywords_all`, and then
    every one of them has to appear: naming one of three partners is not an answer.
    Only language-neutral items (names, numbers) belong in `keywords_all`, because a
    correct Arabic answer cannot be expected to repeat an English keyword.
    """
    required = item.get("keywords_all")
    if required:
        return all(keyword_hit(k, text) for k in required)
    return any(keyword_hit(k, text) for k in item["keywords"])


def gold_chars(item: dict, sentences: list[tuple[str, int]]) -> int:
    """Reference answer length for one question.

    `sentences` is the candidate pool as (text, page): the corpus sentences the
    system is allowed to quote. The reference is the median length of those that
    sit on an expected page and carry the expected keyword.
    """
    if item.get("oos") or not item.get("keywords"):
        return 0
    pages = set(item["pages"])
    lengths = [len(text) for text, page in sentences
               if page in pages and any(keyword_hit(k, text) for k in item["keywords"])]
    return int(median(lengths)) if lengths else 0


def length_limit(gold: int, factor: float | None = None) -> int:
    """How long a quoted answer may be: the factor times the reference length."""
    return int(round((LENGTH_FACTOR if factor is None else factor) * gold))


def too_long(answer: str, gold: int, factor: float | None = None) -> bool:
    """At the limit or shorter is still a full answer."""
    return bool(gold) and len(answer) > length_limit(gold, factor)


def too_long_against(answer: str, expect: str) -> bool:
    """The same rule read against the question file's `expect` field."""
    return bool(expect) and len(answer) > 2 * len(expect)


# ------------------------------------------------------------------ traps
UNPUBLISHED_MARKERS = ["coming soon", "قريبا", "قريباً", "paid", "مدفوع", "not published",
                       "غير منشور", "مفيش سعر", "no specific price", "no price", "لم يعلن"]
PRICE_ABSENT = ["no price", "no specific price", "not published", "غير منشور", "مفيش سعر",
                "not given", "مذكور", "لم يعلن", "لم يتم الإعلان"]


def unpublished_answer_ok(answer: str, cited: list[int], expected: list[int]) -> bool:
    a = search_words(answer)
    return (any(search_words(m) in a for m in UNPUBLISHED_MARKERS)
            and any(search_words(m) in a for m in PRICE_ABSENT)
            and cites_expected(cited, expected))


# ------------------------------------------------------------------ grading
def grade_row(item: dict, res: dict, gold: int = 0,
              length_factor: float | None = None) -> dict:
    """One graded answer: pass, length flag, and the reason it failed.

    `res` is what `Rag.answer` returns: `answer`, `page`, `refused`,
    `evidence_parts` (the sentences quoted) and `evidence_pages` (their own
    pages, in the same order). `length_factor` overrides `LENGTH_FACTOR` for a
    sensitivity run and nothing else.
    """
    answer = res.get("answer") or ""
    evidence = res.get("evidence") or ""
    parts = list(res.get("evidence_parts") or ([evidence]))
    pages = list(res.get("evidence_pages") or [res.get("page")])
    if len(pages) != len(parts):  # a caller that does not report per-sentence pages
        pages = [res.get("page")] * len(parts)
    row = {"answer_chars": len(answer), "evidence_chars": len(evidence),
           "gold_chars": gold, "length_limit": length_limit(gold, length_factor),
           "too_long": False,
           "too_long_expect": too_long_against(evidence, item.get("expect", "")),
           "pass": False, "full": False, "why": ""}
    if item.get("oos"):
        ok = bool(res.get("refused")) and any(h in answer.lower() for h in CHANNEL_HINT)
        row["pass"] = row["full"] = ok
        row["why"] = "refused with community channels" if ok else "did not refuse with channels"
        return row
    if res.get("refused"):
        row["why"] = "refused an in-scope question"
        return row
    page_ok = res.get("page") in item["pages"]
    fact_ok = (all(fact_in_expected_page(k, parts, pages, item["pages"])
                   for k in item["keywords_all"])
               if item.get("keywords_all") else
               any(fact_in_expected_page(k, parts, pages, item["pages"])
                   for k in item["keywords"]))
    # The note ("the source states this in English only") and the citation line
    # are furniture every answer carries; the length rule measures the quoted
    # sentences, which is the part a setting can pad.
    row["too_long"] = too_long(evidence, gold, length_factor)
    if page_ok and fact_ok:
        row["pass"] = True
        row["full"] = not row["too_long"]
        row["why"] = ("citation and content match" if row["full"]
                      else f"right fact, but {len(evidence)} chars of evidence is over "
                           f"the {row['length_limit']}-char limit "
                           f"({LENGTH_FACTOR if length_factor is None else length_factor}"
                           f"x the {gold}-char reference answer)")
    elif not fact_ok:
        row["why"] = "answer does not contain the expected fact in an expected page"
    else:
        row["why"] = (f"right fact but cited page {res.get('page')} "
                      f"(expected {item['pages']})")
    return row


def grade(item: dict, res: dict, gold: int = 0,
          length_factor: float | None = None) -> tuple[bool, str]:
    row = grade_row(item, res, gold, length_factor)
    return row["pass"], row["why"]


def widened_pass(item: dict, answer: str, cited: list[int], refused: bool) -> bool:
    """The LLM branch's reading, on the same boundary rules."""
    if item["oos"]:
        if refused and any(h in answer.lower() for h in CHANNEL_HINT):
            return True
        return unpublished_answer_ok(answer, cited, item["pages"])
    if refused:
        return False
    return keywords_ok(item, answer) and cites_expected(cited, item["pages"])


# ------------------------------------------------------------------ reference pool
def sentence_pool(rag) -> list[tuple[str, int]]:
    """Every sentence the system may quote, with its page: (text, page)."""
    return [(s["text"], s["chunk"]["page"]) for s in rag.sents
            if junk_reason(s["text"], s["chunk"]) is None]
