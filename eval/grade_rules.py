"""Grading rules for the LLM branch: the strict reading and the widened one.

Written down once, applied to every question, never edited per failing question.

STRICT (what eval/run_llm.py reports as PASS):
  in-scope  the expected keyword appears verbatim (after normalisation) in the
            answer AND a cited page is one of the expected pages.
  out-of-scope  the model refuses and names a community channel.

WIDENED (reported next to the strict number):
  1. Numbers in any spelling. "6-9", "6 لـ 9", "من 6 ل 9", "6 to 9", "6–9" all
     normalise to the same token before matching.
  2. A synonym group counts as a match: any member of a group matches any other
     member (outsourcing / الاستعانة بمصادر خارجية / توظيف / staffing, and the
     other groups below).
  3. An unpublished-answer trap passes when the model says the item exists but
     its price or date is not published, and still cites the right page. That is
     the behaviour rule 2a of the system prompt asks for; refusing outright is
     not the only correct answer for those questions.
"""
from __future__ import annotations

import re

from .run_set import norm

SYNONYM_GROUPS = [
    ["outsourcing", "الاستعانةبمصادرخارجية", "توظيف", "staffing", "recruiting"],
    ["training", "تدريب", "تدريبات"],
    ["consulting", "consultations", "استشارات", "استشارة"],
    ["english", "الإنجليزية", "بالانجليزي", "بالإنجليزية"],
    ["notforthecommunity", "don'tneed", "dontneed", "noneed", "مشلازم", "مششرط", "لايلزم"],
    ["verif", "تحقق", "التحقق"],
]

NUM_RANGE = re.compile(r"(?:من\s*)?(\d+)\s*(?:-|–|ل|إلى|to|الى)\s*(\d+)")


def canonical(text: str) -> str:
    """One spelling for both sides: numbers as X-Y, no punctuation, no spaces."""
    t = norm(text)
    t = NUM_RANGE.sub(r"\1-\2", t)
    t = re.sub(r"(\d)(?:ل|إلى|الى|to)(\d)", r"\1-\2", t)
    return re.sub(r"[^0-9a-z\u0621-\u064a]", "", t)


def keyword_hit(keyword: str, answer: str) -> bool:
    """Direct match, or any member of the keyword's synonym group."""
    ka, aa = canonical(keyword), canonical(answer)
    if ka and ka in aa:
        return True
    for group in SYNONYM_GROUPS:
        keys = [canonical(g) for g in group]
        if any(k and k in ka for k in keys):
            return any(k and k in aa for k in keys)
    return False


def cites_expected(pages: list[int], expected: list[int]) -> bool:
    return any(p in expected for p in pages)


UNPUBLISHED_MARKERS = ["comingsoon", "قريبا", "قريباً", "paid", "مدفوع", "notpublished",
                       "غيرمنشور", "مفيشسعر", "nospecificprice", "noprice", "لميعلن"]
PRICE_ABSENT = ["noprice", "nospecificprice", "notpublished", "غيرمنشور", "مفيشسعر",
                "notgiven", "مذكور", "لميعلن", "لميتمالإعلان"]


def unpublished_answer_ok(answer: str, cited: list[int], expected: list[int]) -> bool:
    a = norm(answer)
    return (any(m in a for m in UNPUBLISHED_MARKERS)
            and any(m in a for m in PRICE_ABSENT)
            and cites_expected(cited, expected))


def widened_pass(item: dict, answer: str, cited: list[int], refused: bool) -> bool:
    if item["oos"]:
        from .run_set import CHANNEL_HINT
        if refused and any(h in answer.lower() for h in CHANNEL_HINT):
            return True
        return unpublished_answer_ok(answer, cited, item["pages"])
    if refused:
        return False
    fact = any(keyword_hit(k, answer) for k in item["keywords"])
    return fact and cites_expected(cited, item["pages"])
