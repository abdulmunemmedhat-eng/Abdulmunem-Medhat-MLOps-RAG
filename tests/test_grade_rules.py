"""The grader decides whether a run counted, so it gets tested like code.

Every test here is a shape the old substring grader got wrong, or a rule the new
one adds. The questions and answers are made up: a rule that only holds for a
line somebody wrote a question about is not a rule.
"""
from __future__ import annotations

import pytest

from eval.grade_rules import (LENGTH_FACTOR, gold_chars, grade_row, keyword_hit,
                              length_limit, too_long, too_long_against)


def item(**kw) -> dict:
    base = {"id": "t", "lang": "ar-eg", "q": "q", "expect": "12 video lessons",
            "pages": [9, 10], "keywords": ["12"], "oos": False}
    base.update(kw)
    return base


def res(answer: str, page=9, parts=None, pages=None, refused=False) -> dict:
    parts = parts if parts is not None else [answer]
    return {"answer": answer, "evidence": " ".join(parts), "page": page,
            "refused": refused, "evidence_parts": parts,
            "evidence_pages": pages if pages is not None else [page]}


# ------------------------------------------------------------------ boundaries
def test_a_number_inside_a_date_is_not_the_number_by_the_rule_itself():
    # the rule, on its own: "12" in "2026-12-09" is a date, not the twelve
    assert not keyword_hit("12", "2026-12-09")
    assert not keyword_hit("12", "2026/12/09")
    assert not keyword_hit("12", "12:30 pm")
    assert not keyword_hit("12", "6-12 months")


def test_a_number_glued_to_letters_is_still_the_number():
    # the PDF glues the word to the price: "السعر5000 جنيك" is 5000
    assert keyword_hit("5000", "السعر5000 جنيه")
    assert keyword_hit("5000", "price5000 EGP")
    row = grade_row(item(keywords=["5000"], expect="5000 EGP"),
                    res("السعر5000 جنيه", parts=["السعر5000 جنيه"]))
    assert row["pass"], row["why"]


def test_a_number_inside_a_date_is_not_the_number():
    # t06 passed on "checked 2026-12-09": the fact is 12 video lessons, and the
    # only "12" in the answer was the month of a date.
    answer = "Optional = 6 videos (Docker, FastAPI), checked 2026-12-09."
    row = grade_row(item(), res(answer, parts=[answer]))
    assert not row["pass"]
    assert "expected fact" in row["why"]


def test_a_number_inside_a_longer_number_is_not_the_number():
    answer = "The cohort has 1200 members, and 12.5 hours of video."
    assert not grade_row(item(), res(answer, parts=[answer]))["pass"]


def test_the_standalone_number_still_matches():
    answer = "The course has 12 video lessons, 6 required and 6 optional."
    row = grade_row(item(), res(answer, parts=[answer]))
    assert row["pass"], row["why"]


def test_a_range_keyword_matches_the_arabic_spelling_of_the_range():
    assert keyword_hit("6-9", "المدة من 6 لـ 9 شهور")
    assert keyword_hit("6-9", "6 to 9 months")
    assert not keyword_hit("6-9", "2026-9-1")


def test_a_date_range_keyword_matches_inside_a_full_date():
    # x07's expected answer is "12-13" and the corpus writes 2026-12-13
    assert keyword_hit("12-13", "Sunday 2026-12-13, 7:00 pm Cairo time")


# ------------------------------------------------------------------ arabic
def test_hamza_and_ta_marbuta_are_folded_before_matching():
    assert keyword_hit("آية", "المؤسسة اسمها اية ناصر")          # آ -> ا, ة -> ه
    assert keyword_hit("استشارة", "تحجز استشاره من الموقع")       # ة -> ه
    assert keyword_hit("بدر", "الورشة في جامعة بدر بأسيوط")


def test_arabic_indic_digits_are_the_same_number():
    assert keyword_hit("12", "الكورس فيه ١٢ فيديو")
    assert grade_row(item(), res("الكورس فيه ١٢ فيديو", parts=["الكورس فيه ١٢ فيديو"]))["pass"]


def test_an_english_keyword_matches_a_short_tail():
    # u13's answer is "the Seniors roadmap", x08's is "is never paywalled"
    assert keyword_hit("senior", "Already in MLOps -> the Seniors roadmap.")
    assert keyword_hit("paywall", "community content is never paywalled")


def test_an_english_keyword_does_not_match_inside_a_longer_word():
    # the tail is at most two characters: "senior" is not "seniority"
    assert not keyword_hit("senior", "seniority is a different word")
    assert not keyword_hit("senior", "the seniority ladder at a company")


def test_arabic_folding_does_not_glue_words_together():
    # "خبراء" must not match inside "خبراءنا" or any longer word
    assert not keyword_hit("خبراء", "خبراءنا مش موجودين")


# ------------------------------------------------------------------ page + fact
def test_the_fact_must_come_from_a_sentence_on_the_expected_page():
    # the keyword is in the answer, the cited page is right, but the sentence
    # carrying the keyword came from page 14: that is the two-sentence pass t06
    # used to get for free
    parts = ["The course has 12 video lessons.", "Checked on 2026-12-09 (page 14)."]
    row = grade_row(item(), res(" ".join(parts), page=9, parts=parts, pages=[14, 14]))
    assert not row["pass"]
    assert "expected fact" in row["why"]


def test_a_wrong_cited_page_still_fails():
    answer = "The course has 12 video lessons."
    row = grade_row(item(), res(answer, page=3, parts=[answer], pages=[9]))
    assert not row["pass"]
    assert "cited page 3" in row["why"]


def test_two_sentences_pass_when_the_fact_is_on_the_expected_page():
    parts = ["The course has 12 video lessons.", "Optional = 6 videos."]
    row = grade_row(item(), res(" ".join(parts), page=9, parts=parts, pages=[9, 9]))
    assert row["pass"], row["why"]


# ------------------------------------------------------------------ length
def test_the_length_rule_is_one_constant_times_the_reference():
    # the threshold has one definition: LENGTH_FACTOR x the reference length
    assert LENGTH_FACTOR == 3.0
    assert length_limit(60) == 180 and length_limit(60, 3.0) == 180
    assert length_limit(60, 2.5) == 150 and length_limit(60, 4) == 240
    assert not too_long("x" * 180, 60)
    assert too_long("x" * 181, 60)
    assert not too_long("x" * 181, 60, 4.0)


def test_the_factor_is_what_moves_the_flag():
    answer = "The course has 12 video lessons. " + "padding " * 4   # 64 chars
    assert not too_long(answer, 24, 3.0)     # 72-char limit
    assert too_long(answer, 24, 2.5)         # 60-char limit
    assert not too_long(answer, 24, 4.0)     # 96-char limit


def test_an_answer_over_the_reference_limit_is_flagged_and_is_not_a_full_pass():
    answer = "The course has 12 video lessons. " + "padding " * 30
    gold = 60
    row = grade_row(item(), res(answer, parts=[answer]), gold)
    assert row["pass"] and row["too_long"] and not row["full"]
    assert row["answer_chars"] == len(answer)


def test_an_answer_at_the_reference_limit_is_still_a_full_pass():
    answer = "The course has 12 video lessons."
    gold = (len(answer) + 2) // 3           # the smallest reference the answer fits
    row = grade_row(item(), res(answer, parts=[answer]), gold)
    assert row["full"], row["why"]
    assert not too_long(answer, gold)
    assert length_limit(gold) >= len(answer)


def test_the_expect_field_reading_is_recorded_too():
    # the question files' `expect` is a 3-5 word fact: twice its length is
    # shorter than one sentence, which is why the reference sentence is used
    answer = "The course has 12 video lessons, six required and six optional."
    row = grade_row(item(), res(answer, parts=[answer]), gold=200)
    assert not row["too_long"]
    assert row["too_long_expect"]
    assert too_long_against(answer, "12 video lessons")


def test_gold_chars_is_the_median_of_the_sentences_that_carry_the_fact():
    on_page = ["12 video lessons in the required part",
               "The course has 12 video lessons and 6 optional ones",
               "12"]
    sentences = ([(t, 9 if i == 0 else 10) for i, t in enumerate(on_page)]
                 + [("A sentence on the wrong page with 12 in it", 14),
                    ("A sentence with no fact at all", 9)])
    gold = gold_chars(item(), sentences)
    assert gold == sorted(len(t) for t in on_page)[1]  # the wrong page is not counted


def test_no_reference_means_no_length_rule():
    assert gold_chars(item(), [("nothing here", 3)]) == 0
    assert not too_long("x" * 5000, 0)


# ------------------------------------------------------------------ out of scope
def test_a_refusal_with_the_community_channels_passes_an_out_of_scope_question():
    oos = item(oos=True, pages=[], keywords=[], expect="out of scope")
    answer = "معرفش. اسأل المجتمع على واتساب أو ديسكورد."
    row = grade_row(oos, res(answer, page=None, parts=[answer], pages=[None], refused=True))
    assert row["pass"] and row["full"]


def test_an_answer_to_an_out_of_scope_question_fails():
    oos = item(oos=True, pages=[], keywords=[], expect="out of scope")
    row = grade_row(oos, res("التذكرة بـ 50 جنيه.", page=18))
    assert not row["pass"]


# ------------------------------------------------------------------ synonyms
def test_a_synonym_group_matches_in_both_directions():
    assert keyword_hit("outsourcing", "الاستعانة بمصادر خارجية للشركات")
    assert keyword_hit("توظيف", "we do staffing for companies")
    assert not keyword_hit("outsourcing", "we outsource nothing else")


def test_a_list_answer_needs_every_item():
    """One partner of three is not the answer to "who are the partners"."""
    from eval.grade_rules import keywords_ok
    item = {"keywords": ["zomra"], "keywords_all": ["zomra", "devisionx", "datacamp"]}
    assert keywords_ok(item, "The partners are Zomra, DevisionX and DataCamp.") is True
    assert keywords_ok(item, "The partner is Zomra. No others are listed.") is False


def test_a_single_item_question_still_takes_any_keyword():
    from eval.grade_rules import keywords_ok
    assert keywords_ok({"keywords": ["89", "tool guides"]}, "There are 89 tool guides.") is True


def test_the_recorded_partner_answer_satisfies_the_stricter_rule():
    """The saved answer named all three, so the recorded PASS stands on its own."""
    import csv
    from eval.grade_rules import keywords_ok
    rows = {r["id"]: r for r in csv.DictReader(open("reports/eval_llm_30.csv"))}
    item = {"keywords": ["zomra"], "keywords_all": ["zomra", "devisionx", "datacamp"]}
    assert keywords_ok(item, rows["u07"]["answer"]) is True
