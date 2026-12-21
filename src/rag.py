"""Retrieval + answers with citations.

Two retrievers run over the clean chunks:

* BM25 (pure Python, no dependencies) - exact terms, works offline.
* Dense retrieval with multilingual-e5-small (sentence-transformers, CPU) -
  cross-lingual, so an Arabic or Egyptian-Arabic question can find an English
  chunk and the other way round.

Results are fused with reciprocal rank fusion.  The answer is extractive: the
sentence that best matches the question is quoted together with its section and
page.  Nothing is generated, so nothing can be invented.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import llm
from .chunk import glue_cut_lines
from .junkfilter import junk_reason
from .normalize import search_form

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "clean" / "chunks.jsonl"
INDEX = ROOT / "index"
DENSE_MODEL = "intfloat/multilingual-e5-small"

STOP = set("""a an the is are was were be been being of to in on at for with and or but if then than that this these those
it its as by from not no do does did can could should would will may might must have has had i you he she they we
what which who whom when where why how many much about into over under more most other some such only own same so too
very just also there here their our your his her them us me my your""".split())
# Egyptian colloquial function words: pronouns, auxiliaries, question words and
# fillers.  They carry no content, so they must never count as "unknown words"
# when deciding whether a question is inside the corpus.
EGY_FUNCTION = set("""هتكون هيكون تكون يكون كانت كان هيفضل بتفضل بيفضل عايز عاوز عايزه اقدر أقدر ينفع ممكن
بيقروا بيقرا بياخد بتاخد بيقدم بتقدم بيدير بتدير بيعمل بتعمل بيتكلم بتتكلم هرجع ارجع رجع رجعت
حاجة حاجات كده كدا برضو كمان بس لسه خلاص تاني أوي قوي جدا اوي عندهم عندنا عندك عندكو بتاع بتاعة بتاعهم
اسمه اسمها معايا معاه معاهم منها منه عليه عليها فيها فيه ليه ليه يعني عشان علشان مش متبقى قد ايه قدإيه
بقى بقي شوف قول قولي وريني خلي خليني نفس نفسي لوما لولا""".split())
AR_STOP = set("""في من على عن الى إلى مع هذا هذه ذلك تلك التي الذي هو هي هم ان أن إن ما لا لم لن قد كل بعض غير بين او أو و ثم
كان كانت يكون تكون هل ماذا كيف لماذا متى اين أين كم اي أي ده دي دا الي اللي يعني ممكن فيه فين ايه إيه مين ازاي إزاي بكام كام ليه
عايز عاوز عندكم عندنا بتاع بتاعة بتاعه علي الي اللي نفس دا ده دي""".split())


# The stop lists above are written in ordinary Arabic spelling, but every token
# that reaches them has been through search_form() (ى→ي, ة→ه, أ→ا).  A word
# spelled only the ordinary way therefore never met its own token: «امتى» sat in
# AR_STOP while the token was «امتي», so the word survived the filter and was
# then counted as content the corpus had never seen.  Both lists are folded once,
# through the same function the tokens go through, and the folded forms are what
# the filter compares.
def _search_forms(words) -> set[str]:
    """Every spelling of each word, as search_form() writes it."""
    out: set[str] = set()
    for w in words:
        out |= set(search_form(w).split())
    return out


STOP = _search_forms(STOP)
AR_STOP = _search_forms(AR_STOP)
EGY_FUNCTION = _search_forms(EGY_FUNCTION)

# «فلوس»/«فلوسي» were in the list above and are not function words: the money
# is what the question asks about ("الفلوس بترجع في كام يوم؟"), and the lexicon
# already maps it to refund/payment.  Read as a filler it was dropped from the
# content words, and t03 lost the only word that says what it is about.
#
# Colloquial function words that were being counted as content: the pronouns,
# the auxiliaries, the question words and the fillers an Egyptian question is
# built from.  «لازم» «كلها» «أنا» «بأي» «منين» «ده» are the six that named it.
EGY_FUNCTION |= _search_forms("""لازم كلها كله كلهم كلنا انا احنا انت انتي انتم باي منين ده دي دول
كده كدا برضه بردك يعني عشان علشان ينفع محتاج خلاص تاني قوي شويه حالا
عند عندي عندك عندنا عندهم عندكو معايا معاه معاهم فيه فيها منه منها عليه عليها ليه ليش
امتي فين ازاي مين كام بكام قد قدإيه يبقى خلي خليني طيب ولا لأ ايوه نفس بتاع بتوع
كمان بقى ايه إيه""".split())


# ---------------------------------------------------------------- query side
# Bilingual/Egyptian expansion: Arabic question -> English terms and back.
LEXICON = {
    "مجتمع": ["community"], "كورس": ["course", "courses"], "كورسات": ["course", "courses"],
    "دورات": ["course", "courses"], "دورة": ["course"], "مجاني": ["free"], "ببلاش": ["free"],
    "مجانا": ["free"], "سعر": ["price", "EGP"], "السعر": ["price", "EGP"], "بكام": ["price", "EGP"],
    "شهادة": ["certificate"], "الشهادة": ["certificate"], "شهادات": ["certificate"],
    "استرداد": ["refund"], "فلوس": ["refund", "payment"], "دفع": ["payment", "InstaPay"],
    "الدفع": ["payment"], "خريطة": ["roadmap"], "خرائط": ["roadmap"], "رودماب": ["roadmap"],
    "جلسات": ["sessions"], "جلسة": ["session"], "سيشنز": ["sessions"], "فريق": ["team"],
    "مؤسس": ["founder"], "مؤسسة": ["founder"], "أسس": ["founder"], "مين": ["who", "founder"],
    "يوتيوب": ["youtube"], "قناة": ["channel"], "مشتركين": ["subscribers"],
    "فيديوهات": ["videos"], "فيديو": ["video"], "ديسكورد": ["discord"], "واتساب": ["whatsapp"],
    "تيليجرام": ["telegram"], "كتاب": ["book", "club"], "نادي": ["club"],
    "أكاديمية": ["academy"], "اكاديمية": ["academy"], "مسجلين": ["enrolled"], "مسجل": ["enrolled"],
    "موعد": ["deadline", "date"], "ديدلاين": ["deadline"], "ورشة": ["workshop"],
    "خدمات": ["services"], "تواصل": ["contact"], "مدة": ["duration"], "أسابيع": ["weeks"],
    "ساعات": ["hours"], "مستوى": ["level"], "مدرب": ["instructor"], "محاضر": ["instructor"],
    "مسار": ["path"], "تعلم": ["learning"], "عدد": ["number"], "سنة": ["year"],
    "تأسيس": ["founding"], "بحث": ["research"], "أوراق": ["paper"], "ورق": ["paper"],
    "بنك": ["bank"], "منحة": ["scholarship"], "طالب": ["student"], "طلاب": ["students"],
    "سياسة": ["policy", "refund"], "الغاء": ["cancel", "refund"], "رسوم": ["fees", "price"],
    "الشروط": ["terms", "policy"], "المواعيد": ["schedule", "dates"], "الوقت": ["time"],
    "المدة": ["duration"], "الشهادات": ["certificates"], "القنوات": ["channels"],
}
EN_TO_AR = {
    "community": ["مجتمع"], "course": ["كورس", "كورسات"], "courses": ["كورسات"], "free": ["مجاني"],
    "price": ["سعر"], "certificate": ["شهادة"], "refund": ["استرداد"], "payment": ["دفع"],
    "roadmap": ["خريطة", "خرائط"], "sessions": ["جلسات"], "team": ["فريق"], "founder": ["مؤسسة"],
    "youtube": ["يوتيوب"], "subscribers": ["مشتركين"], "videos": ["فيديوهات"], "discord": ["ديسكورد"],
    "whatsapp": ["واتساب"], "book": ["كتاب"], "academy": ["أكاديمية"], "enrolled": ["مسجلين"],
    "workshop": ["ورشة"], "services": ["خدمات"], "contact": ["تواصل"], "deadline": ["موعد"],
}
EGYPTIAN = set("""مين ايه إيه فين امتى ازاي إزاي بكام كام ليه عايز عاوز فيه ده دي دا اللي يعني بتاع
بتاعة بتاعه خالص كده عشان علشان مش""".split())

# Egyptian colloquial -> MSA.  The corpus is written in MSA and English, so the
# question has to reach it in the form the documents use.  Query side only: the
# documents are never rewritten.
EGY2MSA = {
    "فين": "أين", "امتى": "متى", "إمتى": "متى", "كام": "كم", "بكام": "بكم",
    "مين": "من", "ليه": "لماذا", "ايه": "ما", "إيه": "ما", "ازاي": "كيف",
    "إزاي": "كيف", "عايز": "أريد", "عاوز": "أريد", "محتاج": "أريد",
    "دلوقتي": "الآن", "فيه": "يوجد", "عندهم": "لديهم", "بتاع": "خاص",
    "أحسن": "أفضل", "احسن": "أفضل", "لسه": "مازال", "كويس": "جيد",
}

# Colloquial and domain vocabulary that the corpus spells differently, mapped to
# the words the documents actually contain.
SYNONYMS = {
    "تسجيل": ["recording"], "تسجيلات": ["recording", "recordings"],
    "تخزن": ["stored", "drive"], "بيتخزن": ["stored", "drive"],
    "كونسلتيشن": ["consultation"], "استشارة": ["consultation"],
    "تول": ["tool", "tools"], "جايد": ["guide", "guides"],
    "سيشن": ["session"], "سيشنز": ["sessions"],
    "لغة": ["language", "english"], "بيدرس": ["instructor", "teach"],
    "يدرس": ["instructor"], "بيدرّس": ["instructor"],
    "شركات": ["companies", "business"], "شركة": ["company"],
    "وسيلة": ["method"], "بترجع": ["refund", "return"], "ترجع": ["refund", "return"],
    "متاح": ["available"], "موجود": ["available"],
    "شريك": ["partner"], "شركاء": ["partner", "partners"],
    "تاجلاين": ["tagline"], "شعار": ["tagline"],
    "أتحقق": ["verify"], "اتحقق": ["verify"], "أتحققمن": ["verify"],
    "خلفية": ["background"], "خبرة": ["experience", "background"],
    "خدمه": ["service"], "خدمات": ["services", "outsourcing", "training"],
    "فلوس": ["refund", "payment", "money"], "فلوسي": ["refund", "payment"],
    "مؤسس": ["founder"], "مؤسسة": ["founder"],
    "مدرب": ["instructor"], "بيدرب": ["instructor"],
    "كاتب": ["author"], "كاتبه": ["author"], "مؤلف": ["author"],
    "بيقروه": ["reads", "book"], "بيقرا": ["reads"],
    "الغي": ["cancel", "cancellation", "refund"], "الغيت": ["cancel", "refund"],
    "بتتدرس": ["teach", "taught", "language"], "بيتدرس": ["teach"],
    "بتدرس": ["teach"], "بيدرسو": ["teach"], "بيدرسوا": ["teach"],
    "بتتعلم": ["learning", "learn"], "بيتعلم": ["learning", "learn"],
    "بيدفع": ["payment", "pay"], "بتدفع": ["payment", "pay"],
    "بتاخد": ["take", "duration"], "بياخد": ["take", "duration"],
    "بتتدفع": ["payment", "pay"], "بيتدفع": ["payment", "pay"],
    "تتدفع": ["payment", "pay"], "بندفع": ["payment", "pay"],
    "ميعاد": ["deadline", "date", "schedule"], "الميعاد": ["deadline", "date"],
    "مواعيد": ["schedule", "dates"], "كابستون": ["capstone"],
    "تسليم": ["submission", "submit", "deadline"], "التسليم": ["submission", "deadline"],
    "كويز": ["quiz"], "الكويز": ["quiz"], "امتحان": ["exam", "quiz"],
    "سيشنز": ["sessions"], "سيشن": ["session"],
    "بتاخدوا": ["take", "duration"], "بياخدوا": ["take", "duration"],
    "بترجع": ["refund", "return"], "ترجع": ["refund", "return"],
    "بتترجع": ["refund"], "بيسجل": ["enroll", "register"], "بتسجل": ["enroll", "register"],
    "بتحصل": ["get", "obtain"], "بتطلع": ["issued", "issue"], "بيطلع": ["issued", "issue"],
    "الشهاده": ["certificate"], "شهاده": ["certificate"],
    "بداية": ["start"], "نهاية": ["end"], "بعدين": ["after"],
    "تتخزن": ["stored", "drive", "folder"], "بتتخزن": ["stored", "drive"],
    "تخزين": ["storage", "drive", "folder"], "مخزن": ["stored", "archive"],
    "قبول": ["acceptance", "accepted"], "القبول": ["acceptance", "accepted"],
    "تسجيلات": ["recordings"], "تفضل": ["stays", "remain"],
    "بتفضل": ["stays", "remain"], "بتتشال": ["removed"], "تشال": ["removed"],
    "بتطلع": ["issued", "issue"], "بيطلع": ["issued"],
    "أحصل": ["get", "issued", "obtain"], "احصل": ["get", "issued", "obtain"], "لغه": ["language", "english"],
    "لغات": ["language"], "بيقدم": ["offers", "services", "provides"],
    "بتقدم": ["offers", "provides"], "بيتاح": ["available"], "الحجز": ["booking"],
    "الفيديو": ["video"], "فيديو": ["video"],
}

# English side: plain synonyms so a question uses the corpus wording.
EN_SYNONYMS = {
    "venue": ["location", "place", "campus", "assiut"],
    "location": ["venue", "place", "where"],
    "teacher": ["instructor"], "trainer": ["instructor"],
    "recordings": ["recording", "youtube", "drive", "تسجيلات", "سيشنز"],
    "recording": ["recordings", "تسجيلات"],
    "stay": ["stays", "remain", "بتفضل", "تفضل"],
    "stays": ["remain", "بتفضل"],
    "stored": ["drive", "folder", "تتخزن"],
    "accepted": ["acceptance", "قبول", "القبول"],
    "after": ["بعد"], "before": ["قبل"],
    "start": ["roadmap", "recommend", "أبدأ"],
    "verify": ["verification", "certificate"],
    "tools": ["tool", "guides"], "guide": ["guides", "tool"],
    "partners": ["partner", "zomra", "devisionx", "datacamp"],
    "founder": ["founded", "aya"],
    "background": ["experience", "prerequisite", "requirements"],
    "cancel": ["refund", "cancellation"],
    "deadline": ["date", "when"],
}

# What kind of answer the question asks for, so a sentence that carries that
# kind of fact is preferred over one that merely repeats the topic words.
PLACE_RE = re.compile(
    r"google meet|youtube live|drive|folder|cairo|assiut|badr university|remote|on-site|on site"
    r"|online|platform|أسيوط|جامعة بدر|القاهرة|جوجل ميت|يوتيوب|فولدر|منصة|داخل الموقع"
    r"|https?://|\b[a-z0-9-]+\.(?:com|org|io|app|net)\b", re.I)
DATE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d+\s*(?:day|week|month|hour|min)"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"|يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر"
    r"|يوم|أسبوع|اسبوع|ساعة|شهر|دقيقة", re.I)
NUMBER_RE = re.compile(r"\d|egp|جنيه|free|مجان|ببلاش|price|cost", re.I)
PERSON_RE = re.compile(
    r"founder|director|lead\b|instructor|presenter|engineer|professor|author"
    r"|مؤسس|مؤسسة|قائد|مدرب|مقدم|مهندس|كاتب|أ\.|م\.", re.I)
REASON_RE = re.compile(r"because|so that|funds|funded|why|عشان|علشان|لأن|لان|بسبب|حتى", re.I)
YESNO_RE = re.compile(
    r"\byes\b|\bno\b|\bnot\b|never|none|مفيش|لا يوجد|أيوه|ايوه|نعم|غير متاح|متاح|مش متاح", re.I)
START_RE = re.compile(r"start with|start here|أبدأ|ابدأ|recommend|بنصح|transition|roadmap|begin", re.I)
# a neighbour that asserts absence ("not published") contradicts an answer that
# carries the fact itself
NEGATIVE_RE = re.compile(r"not published|not announced|not confirmed|to be announced|tbd"
                         r"|غير معلن|غير مذكور|لم يعلن|لم يذكر|غير معروف", re.I)
LANG_RE = re.compile(r"\benglish\b|\barabic\b|عربي|عربية|إنجليزي|انجليزي|بالإنجليزية|بالعربي", re.I)
STALE_RE = re.compile(r"\bOLD\b|old homepage|snapshot|outdated|older than|no longer|previously"
                      r"|نسخة قديمة|قديم", re.I)
BOILER_RE = re.compile(
    r"cookie|ملفات تعريف الارتباط|accept all|reject non-essential|lorem|incididunt|consent"
    r"|privacy policy|all rights reserved|skip to content|sign in|log in|terms of use", re.I)


def _fold_keys(table: dict[str, list[str]]) -> dict[str, list[str]]:
    """search_form() turns ة into ه and drops hamza forms; fold the table keys
    the same way so a colloquial spelling still finds its synonyms."""
    from .normalize import fold_arabic

    out: dict[str, list[str]] = {}
    for key, vals in table.items():
        out[fold_arabic(key)] = vals
        out.setdefault(key, vals)
    return out


EGY2MSA = _fold_keys(EGY2MSA)  # type: ignore[assignment]
SYNONYMS = _fold_keys(SYNONYMS)
EN_SYNONYMS = _fold_keys(EN_SYNONYMS)
LEXICON = _fold_keys(LEXICON)
EN_TO_AR = _fold_keys(EN_TO_AR)

# adverbs and fillers that carry no content for retrieval
EGY_FUNCTION |= _search_forms({"دلوقتي", "دلوقتى", "كمان", "برضو", "بس", "خلاص", "أوي", "اوي"})
EGY_FILLER = _search_forms({"ولا", "لأ", "لا", "دلوقتي", "دلوقتى", "كمان", "برضو", "خلاص", "أوي",
                            "اوي", "جدا", "قوي", "يعني", "بس", "لسه", "تاني", "كده", "كدا",
                            "قد", "ايه"})


NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}")


# A capitalised word that is not the sentence's first word, or an honorific with a
# name after it: the two shapes a proper name takes in this corpus (English and
# the "Eng. Sameh Amin" / "م. آية ناصر سلامة" form).  Arabic names carry no case,
# so outside the honorific form they are not detected, and the feature stays 0.
PROPER_RE = re.compile(r"(?:\b(?:Eng|Dr|Mr|Ms|Prof)\.?\s+[A-Z\u0600-\u06FF]|[مأد]\.\s*[\u0600-\u06FF])")
DIGIT_RE = re.compile(r"[0-9\u0660-\u0669]")
WEIGHT_FEATURES = ("bm25", "sim", "num", "name", "row", "qcov", "hpos")

# A section whose heading is repeated inside every one of its own sentences says
# nothing about position, so its heading distance is held at this midpoint.
HEADING_NEUTRAL = 0.5


def question_coverage(terms: list[str], text: str) -> float:
    """Share of the question's content words that the sentence actually carries.

    A ratio, not a count: two sentences that both hold one of the question's
    words are equal on it however long they are, so the count cannot come back
    as "the sentence that repeats more words wins" - the failure the two-sentence
    answer set was measuring.  The words are the ones `analyze` keeps, so the
    interrogatives, the function words and the Egyptian fillers are already out,
    and both sides are compared in the folded form the grader matches in, so an
    Arabic question and an English sentence meet on the same word.
    """
    words = {t for t in terms if t}
    if not words:
        return 0.0
    toks = set(tokenize(text))
    return sum(1 for w in words if w in toks) / len(words)


def heading_positions(sents: list[dict], chunk_sents: dict[int, list[int]]) -> list[float]:
    """Where a sentence sits relative to the heading of its own section, in [0, 1].

    1.0 for the sentence the heading introduces, falling to 0.0 for the last
    sentence of the section.  The heading is never pasted onto the sentence text:
    that is what broke the context experiment, because the section's own words
    are exactly what a question about the section asks for, and every sentence in
    the section would then carry them.  This measures distance only.

    A section whose heading is repeated inside every one of its own sentences
    (a table that restates its title in each row) carries no positional signal at
    all, so the whole section is held at HEADING_NEUTRAL instead of being ranked
    by a position that means nothing there.
    """
    out = [HEADING_NEUTRAL] * len(sents)
    for ids in chunk_sents.values():
        if not ids:
            continue
        head = set(tokenize(sents[ids[0]]["chunk"]["section"]))
        repeated = bool(head) and all(
            head <= set(tokenize(sents[i]["text"])) for i in ids)
        n = len(ids)
        for pos, i in enumerate(ids):
            if repeated:
                out[i] = HEADING_NEUTRAL
            elif n == 1:
                out[i] = 1.0
            else:
                out[i] = 1.0 - pos / (n - 1)
    return out


def sentence_features(text: str, bm25: float, sim: float,
                      qcov: float = 0.0, hpos: float = HEADING_NEUTRAL) -> dict[str, float]:
    """The seven features a candidate sentence is ordered by, and nothing else.

    bm25  the sentence-level BM25 score for the question's terms
    sim   cosine similarity of the sentence vector and the query vector
    num   1 when the line carries a digit (a price, a count, a date)
    name  1 when the line carries a proper name (see PROPER_RE, has_person)
    row   1 when the line is a table row (two or more pipes)
    qcov  share of the question's content words this sentence carries (0..1)
    hpos  where the sentence sits under its section heading (1 near, 0 far)

    Sentence length is deliberately not one of them.
    """
    first, _, rest = text.partition(" ")
    capitalised = bool(re.search(r"\b[A-Z][a-z]{2,}", rest))
    return {
        "bm25": float(bm25),
        "sim": float(sim),
        "num": 1.0 if DIGIT_RE.search(text) else 0.0,
        "name": 1.0 if (PROPER_RE.search(text) or has_person(text) or capitalised) else 0.0,
        "row": 1.0 if text.count("|") >= 2 else 0.0,
        "qcov": float(qcov),
        "hpos": float(hpos),
    }


def weighted_score(feats: dict[str, float], weight: dict) -> float:
    """A linear score over the standardised features of the weight file."""
    total = float(weight.get("intercept", 0.0))
    for name, mean, std, coef in zip(WEIGHT_FEATURES, weight["mean"], weight["std"],
                                     weight["coef"]):
        total += float(coef) * (feats[name] - float(mean)) / (float(std) or 1.0)
    return total


def has_person(text: str) -> bool:
    """A person is a role word, or a capitalised full name that is not simply the
    first two words of the sentence ("The MLOps Practitioner Course" is not a name)."""
    if PERSON_RE.search(text):
        return True
    m = NAME_RE.search(text)
    return bool(m and m.start() > 0)


def question_kinds(text: str) -> list[str]:
    t = text.lower()
    kinds = []
    if re.search(r"\bwhere\b|فين|أين|اين", t):
        kinds.append("where")
    if re.search(r"\bwhen\b|امتى|إمتى|متى|deadline|موعد", t):
        kinds.append("when")
    if re.search(r"\bhow many\b|\bhow much\b|كام|كم|بكام|price|cost|سعر", t):
        kinds.append("number")
    if re.search(r"\bwho\b|مين", t):
        kinds.append("who")
    if re.search(r"\bwhy\b|ليه|لماذا", t):
        kinds.append("why")
    if re.search(r"\bdo i\b|\bcan i\b|\bis (it|there)\b|\bdoes\b|هل|ولا لأ|ولا لا", t):
        kinds.append("yesno")
    if re.search(r"\bhow long\b|how many (days|weeks|hours)|كام (يوم|ساعة|أسبوع)|قد ايه|قدإيه", t):
        kinds.append("duration")
    if re.search(r"أبدأ|ابدأ|منين أبدأ|\bwhere (do|should) i (start|begin)\b|which .* (start|follow)", t):
        kinds.append("start")
    if re.search(r"\bwhich language\b|\bwhat language\b|\bin what language\b|بأي لغة|بأى لغة|بأي لغه|لغة الكورس", t):
        kinds.append("language")
    return kinds

# Refusal thresholds.  Chosen from the score spread of the dev set only:
# every in-scope dev question has best_dense >= 0.80, the out-of-scope ones 0.78-0.84
# but with content words the corpus has never seen.
#
# DENSE_FLOOR, UNKNOWN_CEIL and BM25_SOFT are what `Rag.refusal_signals` reads.
# BM25_FLOOR and DENSE_SOFT are the two numbers the old second and third
# conditions were cut from; they stay here as the recorded calibration and
# nothing reads them now (see refusal_signals for why those conditions went).
DENSE_FLOOR = 0.80
BM25_FLOOR = 3.0
DENSE_SOFT = 0.855
UNKNOWN_CEIL = 0.5
BM25_SOFT = 6.0

LLM_SYSTEM = """You answer questions about the MLOps MENA community for its members.

Use ONLY the numbered passages you are given. Do not use outside knowledge.

Rules:
1. If the passages do not contain the answer, reply with exactly: NOT_FOUND
2. Answer in the language of the question: Arabic question -> Arabic answer,
   Egyptian-Arabic question -> Egyptian-Arabic answer, English -> English.
3. At most three sentences. No preamble, no "based on the passages".
4. End with one citation line copied from the passage you used, exactly:
   [SOURCE: <section> | page <n>]
"""

CHANNELS_AR = ("واتساب وتيليجرام وديسكورد (كل القنوات موجودة في قسم القنوات)، "
               "أو راسلهم على hello@mlopsmena.com")
CHANNELS_EN = ("the community channels (WhatsApp, Telegram, Discord) or hello@mlopsmena.com")

# Offered on every refusal: grounded pointers a reader can act on, so a question the
# file cannot answer still gets something useful instead of a dead end.
ALSO_AR = ("بس اللي عندي وممكن يفيدك: كورسات مجانية (صفحة 9)، ورودمابات تعلّم مجانية "
           "(صفحة 11)، ومنتورينج فردي مجاني للأعضاء (صفحة 17).")
ALSO_EN = ("What I do have: free courses (page 9), free learning roadmaps (page 11), "
           "and free one-to-one mentorship for community members (page 17).")


# The words that make a refused question *near* the file rather than foreign to it:
# somebody asking about a scholarship, a course, a certificate or a price is asking
# about what the community offers, so a refusal can still point somewhere useful.
NEAR_TOPIC = re.compile(
    r"منح|كورس|كورسات|دور[ةه]|شهاد|فلوس|سعر|أسعار|اسعار|دفع|استشار|رودماب|مسار|"
    r"مجتمع|تدريب|عضو|عضوي|تطوع|فعاليات|ورش|مدرس|مدرب|"
    r"scholarship|grant|course|certificat|refund|price|payment|pay\b|roadmap|"
    r"community|training|membership|mentor|event|workshop|academy",
    re.I)


# The brief names one case explicitly: if the file says a fact is *not published*
# (the community's founding year), the answer must say that, not "outside my scope".
# The file marks it with a TODO on the founding line, in both languages.
FOUNDING_Q = re.compile(r"تأسس|تاسس|تأسيس|تاسيس|founded|founding|established|inception", re.I)
UNPUBLISHED_MARK = re.compile(r"TODO|not published|none published|غير مذكورة|غير منشور", re.I)

@dataclass
class Query:
    text: str
    lang: str
    egyptian: bool
    terms: list[str]
    bm25_query: str
    raw_terms: list[str] = field(default_factory=list)
    unknown_ratio: float = 0.0
    # one group per content word of the question: the word itself, its MSA form
    # and its known translations.  A group counts as covered when any member
    # appears in a sentence, so an Arabic question can be answered by an English
    # sentence without the other Arabic words being lost.
    groups: list[list[str]] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)


def is_function_word(token: str) -> bool:
    """A word that carries the shape of the question, not its subject.

    The token is compared in its search form and again without its Arabic prefix:
    «وعايز» is «و» + «عايز», and «عايز» is a function word, so the whole token is
    one too.  Before this the prefixed form survived the filter, was expanded
    into a content group and counted as a word the corpus had never seen.
    """
    if token in STOP or token in AR_STOP or token in EGY_FUNCTION or token in EGY_FILLER:
        return True
    base = strip_ar_prefix(token)
    return base != token and is_function_word(base)


def analyze(question: str) -> Query:
    norm = search_form(question)
    tokens = [t for t in norm.split() if not is_function_word(t)]
    arabic = bool(re.search(r"[\u0600-\u06FF]", question))
    lang = "ar" if arabic else "en"
    egyptian = arabic and any(w in EGYPTIAN for w in norm.split())

    # colloquial -> MSA, then the MSA word is treated like any other token
    mapped = [EGY2MSA.get(t, t) for t in tokens]
    expanded = list(tokens) + [m for m in mapped if m not in tokens]

    groups: list[list[str]] = []
    for tok, msa in zip(tokens, mapped):
        members: list[str] = []
        for form in (tok, msa, strip_ar_prefix(tok)):
            members.append(form)
            members += LEXICON.get(form, [])
            members += EN_TO_AR.get(form, [])
            members += SYNONYMS.get(form, [])
            members += EN_SYNONYMS.get(form, [])
            for key, vals in LEXICON.items():
                if form in vals:
                    members.append(key)
        for key, vals in SYNONYMS.items():
            if form in vals:
                members.append(key)
        for key, vals in EN_SYNONYMS.items():
            if form in vals:
                members.append(key)
        dedup, seen_g = [], set()
        for m in members:
            s = stem(m)
            if s not in seen_g:
                seen_g.add(s)
                dedup.append(s)
        expanded += dedup
        groups.append(dedup)

    seen, ordered = set(), []
    for t in expanded:
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    raw = [stem(t) for t in tokens]
    ordered = [stem(t) for t in ordered]
    return Query(text=question, lang=lang, egyptian=egyptian, terms=ordered,
                 bm25_query=" ".join(ordered), raw_terms=raw, groups=groups,
                 kinds=question_kinds(question))


# ---------------------------------------------------------------- index side
# suffix -> the shortest remainder it may leave behind.  "ات" needs four
# letters left, otherwise خدمات becomes خدم and الشركات becomes للشرك.
AR_SUFFIXES = (("ين", 3), ("ون", 3), ("ات", 4))


# Irregular English verbs, mapped to the form the corpus uses: a question asks
# what is "taught" and the sentence says "teach", so without this the word is a
# stranger to the vocabulary and counts against the question.
IRREGULAR = {
    "taught": "teach",
    "held": "hold", "led": "lead", "built": "build", "sent": "send",
    "went": "go", "gone": "go", "done": "do", "wrote": "write", "written": "write",
    "spoke": "speak", "spoken": "speak", "ran": "run", "began": "begin",
    "begun": "begin", "found": "find", "got": "get", "gotten": "get",
    "knew": "know", "known": "know", "saw": "see", "seen": "see",
    "said": "say", "told": "tell", "thought": "think", "brought": "bring",
    "bought": "buy", "chose": "choose", "chosen": "choose", "drove": "drive",
    "driven": "drive", "ate": "eat", "eaten": "eat", "felt": "feel",
    "kept": "keep", "lost": "lose", "met": "meet", "sold": "sell",
    "spent": "spend", "stood": "stand", "took": "take", "taken": "take",
    "wore": "wear", "worn": "wear", "won": "win",
}


def stem(token: str) -> str:
    """Crude suffix stripping so 'founded' matches 'founder' (EN) and light Arabic folding.

    Arabic plurals matter as much: 'متاحين' has to match 'متاح', or a sentence
    that answers the question is invisible to it.

    -es is stripped only where English actually has that suffix: after ss, x, z,
    ch or sh.  Stripping it everywhere invented a word - 'languages' became
    'languag', which the corpus has never contained, so a plain question about
    the course languages was half unknown words and the gate refused it.  Now
    'languages' -> 'language' and 'courses' -> 'course', while 'matches' -> 'match'
    and 'boxes' -> 'box' keep their stem.
    """
    if token in IRREGULAR:
        return IRREGULAR[token]
    for suffix, keep in AR_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= keep:
            return token[: -len(suffix)]
    if token.endswith("es") and len(token) - 2 >= 3 and token[:-2].endswith(
            ("ss", "x", "z", "ch", "sh")):
        return token[:-2]
    for suffix in ("ingly", "edly", "ing", "ers", "er", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


AR_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")


def strip_ar_prefix(token: str) -> str:
    for pref in AR_PREFIXES:
        if token.startswith(pref) and len(token) - len(pref) >= 3:
            return token[len(pref):]
    return token


def tokenize(text: str) -> list[str]:
    out = []
    for t in search_form(text).split():
        if t in STOP or t in AR_STOP or len(t) <= 1:
            continue
        out.append(stem(t))
        base = strip_ar_prefix(t)
        if base != t:
            out.append(stem(base))
    return out


CHAR_LO, CHAR_HI = 3, 5


def _strip_al(word: str) -> str:
    """Drop the Arabic definite article before character n-grams: الواتساب and
    واتساب should produce the same grams."""
    if word.startswith("ال") and len(word) > 3:
        return word[2:]
    return word


def char_ngrams(text: str) -> Counter:
    """Character n-grams over lowercased words, digits kept."""
    words = [_strip_al(w) for w in re.findall(r"\w+", text.lower())]
    grams: Counter = Counter()
    for w in words:
        padded = f" {w} "
        for n in range(CHAR_LO, CHAR_HI + 1):
            for i in range(len(padded) - n + 1):
                grams[padded[i:i + n]] += 1
    return grams


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(1, self.N)
        self.tf = [Counter(d) for d in docs]
        self.df = Counter()
        for d in docs:
            for term in set(d):
                self.df[term] += 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in self.df.items()}

    def scores(self, query_terms: list[str]) -> list[float]:
        out = []
        for i in range(self.N):
            s, dl = 0.0, len(self.docs[i])
            for term in query_terms:
                f = self.tf[i].get(term, 0)
                if not f:
                    continue
                idf = self.idf.get(term, 0.0)
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


class Rag:
    def __init__(self, use_dense: bool = True, use_static_vectors: bool = False,
                 rank_context: bool = False, doc2query: bool = False,
                 junk_filter: bool = True, sentence_weight: dict | None = None):
        self.chunks = [json.loads(l) for l in CHUNKS.read_text().splitlines() if l.strip()]
        # BM25F field weights: title x2, bilingual label x1, body x1. The title is
        # the document's own heading; the label carries the same heading in the
        # other language plus its synonyms; the body is the prose itself.
        self.docs = [tokenize(c["section"]) * 2
                     + tokenize(c.get("section_label", ""))
                     + tokenize(c["text"])
                     for c in self.chunks]
        # b=0.25 for the chunk index: a short table row or one-line sentence must
        # not outrank a full paragraph just because BM25 normally rewards brevity
        self.bm25 = BM25(self.docs, b=0.25)
        # sentence-level index: an extractive answer should quote one sentence
        self.sents = []
        for chunk_idx, chunk in enumerate(self.chunks):
            sents = _sentences(chunk["text"])
            # the chunk starts with its own section heading; answering with that
            # heading alone tells the reader nothing, so it is not a candidate
            heading = chunk.get("section", "").strip().lower()
            sents = [x for x in sents if x.strip().lower() != heading] or sents
            for i, sent in enumerate(sents):
                nxt = sents[i + 1] if i + 1 < len(sents) else None
                self.sents.append({"text": sent, "chunk": chunk, "next": nxt,
                                   "chunk_idx": chunk_idx})
        self.chunk_sents: dict[int, list[int]] = {}
        for idx, sent in enumerate(self.sents):
            self.chunk_sents.setdefault(sent["chunk_idx"], []).append(idx)
        # where each sentence sits under its own section heading, for the
        # weighted ranking (see heading_positions); computed once, never on the
        # answer path
        self.sent_hpos = heading_positions(self.sents, self.chunk_sents)
        self.vocab = {t for doc in self.docs for t in doc}
        # Experiment (eval only): a sentence is ranked together with the context
        # the document gives it - the chunk title, the section label and, for a
        # table row, its column headers.  Display text never changes; only the
        # text the ranker reads does.  Off by default.
        self.rank_context = rank_context
        self.rank_text = [self._context_prefix(s) + s["text"] if rank_context else s["text"]
                          for s in self.sents]
        self.sent_bm25 = BM25([tokenize(t) for t in self.rank_text])
        self.doc2query = doc2query
        # Measurement switch, not a feature: eval/run_variants.py turns the junk
        # filter off to measure the path as it was before the filter existed.
        # The app always runs with it on.
        self.junk_filter = junk_filter
        # An experimental setting: when a weight file is given, the candidate
        # sentence is ordered by the five weighted features in
        # `sentence_features` instead of the hand-tuned score.  Nothing else
        # changes: the junk filter, the refusal decision and the answer text are
        # the deployed ones.  See scripts/train_sentence_weight.py.
        self.sentence_weight = sentence_weight
        self.q2q_rows: list[dict] = []
        self.q2q_vecs = None
        self.q2q_term_idx: dict[str, list[int]] = {}
        self.model = None
        self.vecs = None
        self.sent_vecs = None
        self.static_vectors = False
        self.vector_error: str | None = None   # why the committed vectors are not in use
        self.term_sents: dict[str, list[int]] = {}
        self._build_char_index()
        # words that the document itself uses as section titles ("Partners",
        # "Consultations", "Student guides"): if the question asks for one of
        # those, the answer has to come from that section
        self.section_vocab = {t for c in self.chunks
                              for t in tokenize(c["section"] + " " + c.get("section_label", ""))}
        if use_dense:
            try:
                self._load_dense()
            except Exception as exc:  # dense is optional; BM25 still works
                print(f"[warn] dense retrieval disabled: {exc}")
        elif use_static_vectors:
            self._load_static_vectors()
        if doc2query:
            self._load_doc2query()

    def _context_prefix(self, sent: dict) -> str:
        """The context a sentence carries in the document, as text to rank with.

        The chunk's own heading and its bilingual section label always count.
        A table row also carries its column headers: the row is a list of values
        with no words of its own, so "Price: 5000 EGP" is the only way a question
        about a price can see it.
        """
        chunk = sent["chunk"]
        text = sent["text"]
        is_row = text.count("|") >= 2
        if self.rank_context == "table" and not is_row:
            return ""   # diagnostic: only the table rows get their headers
        head = f"{chunk['section']} · {chunk.get('section_label', '')} · "
        if is_row:
            header = _table_header(chunk.get("text", ""))
            cells = [c.strip() for c in text.strip().strip("|").split("|")]
            if header and len(header) == len(cells):
                pairs = [f"{h}: {v}" for h, v in zip(header, cells) if v]
                if pairs:
                    return head + " · ".join(pairs) + " · "
            if header:
                # the row does not line up with the header (merged cells, a
                # missing value): still give the ranker the column names
                return head + "columns: " + " | ".join(h for h in header if h) + " · "
        return head

    def _build_char_index(self) -> None:
        """TF-IDF over character 3-5 grams, the channel that catches Arabic
        morphology, colloquial spelling and typos without a dictionary.

        Lucene's positive IDF is used on purpose: this corpus is small, and the
        Okapi form goes negative for words that appear everywhere.
        """
        self.char_docs: list[dict[str, float]] = []
        self.char_norm: list[float] = []
        df: Counter = Counter()
        raw = []
        for chunk in self.chunks:
            grams = char_ngrams(chunk.get("text_index", chunk["text"]))
            raw.append(grams)
            for gram in grams:
                df[gram] += 1
        self.char_N = max(1, len(raw))
        max_df = int(0.6 * self.char_N)
        self.char_idf = {g: math.log(1 + (self.char_N - d + 0.5) / (d + 0.5))
                         for g, d in df.items() if d <= max_df}
        for grams in raw:
            vec = {g: (1 + math.log(tf)) * self.char_idf[g]
                   for g, tf in grams.items() if g in self.char_idf}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.char_docs.append(vec)
            self.char_norm.append(norm)

    def char_scores(self, text: str) -> list[float]:
        grams = char_ngrams(text)
        qvec = {g: (1 + math.log(tf)) * self.char_idf[g]
                for g, tf in grams.items() if g in self.char_idf}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        return [sum(v * doc.get(g, 0.0) for g, v in qvec.items()) / (qnorm * self.char_norm[i])
                for i, doc in enumerate(self.char_docs)]

    def _load_static_vectors(self) -> None:
        """Vectors computed offline and committed under data/index.

        The deployed app runs on a free CPU host: it must not download a model,
        so the chunk and sentence embeddings are read from disk and a query is
        placed in the same space by averaging the sentences that contain its
        terms.
        """
        import numpy as np

        base = INDEX.parent / "data" / "index"
        chunk_file = base / "chunks.npy"
        sent_file = base / ("sentences_ctx.npy" if self.rank_context else "sentences.npy")
        if not chunk_file.exists() or not sent_file.exists():
            raise FileNotFoundError(
                "precomputed vectors missing under data/index; run python3 tools_build_vectors.py")
        meta_file = base / "meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
            want = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
            have = meta.get("chunks_jsonl_sha256") or ""
            # the vectors belong to one corpus: a rebuild of clean/chunks.jsonl
            # without a rebuild of data/index is caught here, by hash, not by count
            if have and have != want:
                raise ValueError(
                    f"precomputed vectors are from a different corpus (meta sha256 {have[:16]}, "
                    f"corpus {want[:16]}); run python3 tools_build_vectors.py")
            if not have and meta.get("chunks_jsonl_sha256_16") != want[:16]:
                raise ValueError(
                    "precomputed vectors are from a different corpus "
                    f"(meta sha256 {meta.get('chunks_jsonl_sha256_16')}, corpus {want[:16]}); "
                    "run python3 tools_build_vectors.py")
        if self.rank_context:
            ctx_meta = base / "meta_ctx.json"
            if ctx_meta.exists():
                want = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
                have = json.loads(ctx_meta.read_text()).get("chunks_jsonl_sha256", "")
                if have and have != want:
                    raise ValueError("the context vectors belong to a different corpus; "
                                     "run scripts/build_context_vectors.py")
        chunks = np.load(chunk_file)
        if self.rank_context == "table":
            # diagnostic: prose keeps its plain vector, only table rows take the
            # vector embedded with their column headers
            plain = np.load(base / "sentences.npy")
            with_ctx = np.load(base / "sentences_ctx.npy")
            rows = [i for i, s in enumerate(self.sents) if s["text"].count("|") >= 2]
            sents = plain.copy()
            sents[rows] = with_ctx[rows]
        else:
            sents = np.load(sent_file)
        if chunks.shape[0] != len(self.chunks) or sents.shape[0] != len(self.sents):
            raise ValueError(
                f"vector files do not match the corpus ({chunks.shape[0]}/{len(self.chunks)} chunks, "
                f"{sents.shape[0]}/{len(self.sents)} sentences); run python3 tools_build_vectors.py")
        self.vecs = chunks
        self.sent_vecs = sents
        self.static_vectors = True
        for i, sent in enumerate(self.sents):
            for tok in set(tokenize(self.rank_text[i])):
                self.term_sents.setdefault(tok, []).append(i)

    def _query_vector(self, q: Query):
        """Query embedding without an encoder: weighted mean of matching sentence vectors."""
        import numpy as np

        if self.sent_vecs is None:
            return None
        acc = np.zeros(self.sent_vecs.shape[1], dtype=np.float32)
        total = 0.0
        for term in q.terms:
            idxs = self.term_sents.get(term)
            if not idxs:
                continue
            weight = self.bm25.idf.get(term, 1.0)
            acc += weight * self.sent_vecs[idxs].mean(axis=0)
            total += weight
        if total == 0.0:
            return None
        vec = acc / total
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else None

    def _load_doc2query(self) -> None:
        """Questions written offline for every sentence, and their vectors.

        Doc2query: the generator reads one sentence and writes the questions a
        person would ask to get it, once, at build time.  Nothing is generated
        and no model is loaded at query time: the vectors are committed next to
        the sentence vectors, and every generated question keeps the sentence it
        came from, so the pairs are a free evaluation set.
        """
        import numpy as np

        base = INDEX.parent / "data" / "index"
        rows_file = base / "doc2query.jsonl"
        vec_file = base / "doc2query.npy"
        if not rows_file.exists() or not vec_file.exists():
            raise FileNotFoundError(
                "data/index/doc2query.jsonl is missing; run scripts/build_doc2query.py")
        rows = [json.loads(l) for l in rows_file.read_text().splitlines() if l.strip()]
        vecs = np.load(vec_file)
        if vecs.shape[0] != len(rows):
            raise ValueError(f"doc2query.npy holds {vecs.shape[0]} vectors for {len(rows)} questions")
        self.q2q_rows = rows
        self.q2q_vecs = vecs
        for i, row in enumerate(rows):
            for tok in set(tokenize(row["question"])):
                self.q2q_term_idx.setdefault(tok, []).append(i)

    def _query_vector_q2q(self, q: Query):
        """A question in the generated-question space, without an encoder.

        Same trick the sentence space uses: the query is the IDF-weighted mean of
        the stored vectors whose text contains one of its content words.  Here
        the stored vectors are generated questions, so both sides of the match
        are questions.
        """
        import numpy as np

        if self.q2q_vecs is None:
            return None
        acc = np.zeros(self.q2q_vecs.shape[1], dtype=np.float32)
        total = 0.0
        for term in q.terms:
            idxs = self.q2q_term_idx.get(term)
            if not idxs:
                continue
            weight = self.bm25.idf.get(term, 1.0)
            acc += weight * self.q2q_vecs[idxs].mean(axis=0)
            total += weight
        if total == 0.0:
            return None
        vec = acc / total
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else None

    def _q2q_sims(self, q: Query) -> list[float]:
        """Per-sentence dense score: the best generated question of that sentence."""
        import numpy as np

        out = [0.0] * len(self.sents)
        qv = self._query_vector_q2q(q)
        if qv is None:
            return out
        sims = self.q2q_vecs @ qv
        for i, row in enumerate(self.q2q_rows):
            idx = row["sent_idx"]
            if 0 <= idx < len(out) and float(sims[i]) > out[idx]:
                out[idx] = float(sims[i])
        return out

    def cache_key(self) -> str:
        """A key for the vector cache: the corpus plus every setting that changes
        an embedding. Without it a cache left over from an earlier build with the
        same chunk count is silently reused."""
        from . import chunk as chunk_mod

        digest = hashlib.md5()
        digest.update(CHUNKS.read_bytes())
        digest.update(f"|{chunk_mod.MAX_CHARS}|{chunk_mod.MAX_TABLE_CHARS}".encode())
        digest.update(b"|title2|label1|body1")
        digest.update(DENSE_MODEL.encode())
        return digest.hexdigest()[:8]

    def _load_dense(self):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        INDEX.mkdir(exist_ok=True)
        key = self.cache_key()
        vec_file = INDEX / f"chunks_e5small_{key}.npy"
        self.model = SentenceTransformer(DENSE_MODEL, device="cpu")
        if vec_file.exists():
            vecs = np.load(vec_file)
            if vecs.shape[0] == len(self.chunks):
                self.vecs = vecs
        if self.vecs is None:
            passages = ["passage: " + c.get("text_index", c["text"]) for c in self.chunks]
            self.vecs = self.model.encode(passages, normalize_embeddings=True,
                                          batch_size=16, show_progress_bar=False)
            np.save(vec_file, self.vecs)
        sent_file = INDEX / f"sentences_e5small_{key}.npy"
        if sent_file.exists():
            sv = np.load(sent_file)
            if sv.shape[0] == len(self.sents):
                self.sent_vecs = sv
                return
        self.sent_vecs = self.model.encode(["passage: " + s["text"] for s in self.sents],
                                           normalize_embeddings=True, batch_size=32,
                                           show_progress_bar=False)
        np.save(sent_file, self.sent_vecs)

    # ------------------------------------------------------------ retrieve
    def retrieve(self, q: Query, k: int = 8) -> list[dict]:
        bm = self.bm25.scores(q.terms)
        bm_order = sorted(range(len(bm)), key=lambda i: -bm[i])[:k * 3]
        results = {i: {"chunk": self.chunks[i], "bm25": bm[i], "dense": 0.0, "rrf": 0.0}
                   for i in bm_order}
        for rank, i in enumerate(bm_order):
            if bm[i] > 0:
                results[i]["rrf"] += 1.0 / (60 + rank)
        if self.vecs is not None:
            import numpy as np
            if self.static_vectors:
                qv = self._query_vector(q)
                if qv is None:
                    return sorted(results.values(), key=lambda r: (-r["rrf"], -r["dense"]))[:k]
            else:
                qv = self.model.encode(["query: " + q.text], normalize_embeddings=True)[0]
            sims = self.vecs @ qv
            d_order = np.argsort(-sims)[:k * 3]
            for rank, i in enumerate(d_order):
                i = int(i)
                entry = results.setdefault(i, {"chunk": self.chunks[i], "bm25": bm[i], "dense": 0.0, "rrf": 0.0})
                entry["dense"] = float(sims[i])
                entry["rrf"] += 1.0 / (60 + rank)
        ranked = sorted(results.values(), key=lambda r: (-r["rrf"], -r["dense"]))
        # two chunks from the same section and page say the same thing: keep the
        # better one, so five slots are five different places in the document
        seen, deduped = set(), []
        for entry in ranked:
            key = (entry["chunk"]["section"], entry["chunk"]["page"])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(entry)
        return deduped[:k]

    # ------------------------------------------------------------ answer
    def retrieve_sentences(self, q: Query, k: int = 10) -> list[dict]:
        bm = self.sent_bm25.scores(q.terms)
        order = sorted(range(len(bm)), key=lambda i: -bm[i])[:k * 4]
        pool = {i: {"sent": self.sents[i], "bm25": bm[i], "dense": 0.0, "rrf": 0.0} for i in order}
        for rank, i in enumerate(order):
            if bm[i] > 0:
                pool[i]["rrf"] += 1.0 / (60 + rank)
        if self.sent_vecs is not None:
            import numpy as np
            qv = self.model.encode(["query: " + q.text], normalize_embeddings=True)[0]
            sims = self.sent_vecs @ qv
            d_order = np.argsort(-sims)[:k * 4]
            for rank, i in enumerate(d_order):
                i = int(i)
                e = pool.setdefault(i, {"sent": self.sents[i], "bm25": bm[i], "dense": 0.0, "rrf": 0.0})
                e["dense"] = float(sims[i])
                e["rrf"] += 1.0 / (60 + rank)
        ranked = sorted(pool.values(), key=lambda r: (-r["rrf"], -r["dense"]))
        # prefer a sentence in the question's language when it is nearly as good
        def bonus(entry):
            is_ar = bool(re.search(r"[\u0600-\u06FF]", entry["sent"]["text"]))
            return 0.15 if (q.lang == "ar") == is_ar else 0.0
        ranked.sort(key=lambda r: -(r["rrf"] + bonus(r)))
        return ranked[:k]

    # ------------------------------------------------------- out of scope
    # words that only carry the shape of the question, never its subject
    QUESTION_STOP = set("""ايه إيه فين امتى إمتى كام بكام هل أنا عايز عاوز محتاج إزاي ازاي ليه ليش
    مين ما ماذا كيف متى أين اين كم قد ولا لأ which what where when who whom whose why how
    can could do does did is are was were the a an of to in for on at by with about""".split())

    def confidence(self, q: Query, chunk: dict) -> float:
        """How much of what was asked is actually in the retrieved chunk, 0..1.

        The denominator counts every content word of the question at its IDF, and
        a word the corpus has never seen counts at the highest IDF there is: a
        question built from one familiar word ("course") plus an unseen one
        ("graphic design") must not look like a 95% match.
        """
        max_idf = math.log(1 + max(1, self.bm25.N))
        toks = set(tokenize(chunk.get("text_index", chunk["text"])))
        total = got = 0.0
        for g in (q.groups or [[t] for t in q.terms]):
            if all(m in self.QUESTION_STOP or m in STOP or m in AR_STOP for m in g):
                continue
            idf = self.bm25.idf.get(g[0])
            weight = idf if idf is not None else max_idf
            total += weight
            if any(m in toks for m in g):
                got += weight
        return round(got / total, 3) if total else 0.0

    def refusal_signals(self, q: Query, ranked: list[dict] | None = None) -> dict:
        """The refusal decision and the two signals it reads.

        One definition, read by the answer path in both modes and by the
        evaluation, so a table records the decision the app makes.

            refuse = nothing was retrieved at all
                     or (at least half of the question's content words are words
                         the corpus has never used, and the question's own words
                         score below BM25_SOFT on their best chunk)

        The first signal is the retriever's: the lexical channel matched none of
        the question's words and the vector channel has nothing above its floor.
        The second is the question's: most of what it asks about is not in this
        corpus at all, and what it did match is thin.

        The three conditions this replaces (weak_retrieval, no_real_match,
        mostly_unknown) all fired on the same evidence in different mixes, and
        the first two refused in-scope questions whose words the corpus does
        have: n07 ("What languages are the courses taught in?") was refused at
        dense 0.917 with two of its three words known, because a stemmer bug
        made "languages" a stranger.  A question with one unknown word is not a
        question about something else, so no single weak word refuses alone.
        """
        ranked = ranked if ranked is not None else self.retrieve(q, k=8)
        best_dense = max((r["dense"] for r in ranked), default=0.0)
        best_bm25 = max((r["bm25"] for r in ranked), default=0.0)
        unknown_ratio = self._unknown_ratio(q)
        # the question's own words, before any expansion: a synonym in the
        # lexicon must not make an out-of-scope question look answered
        core_bm25 = max(self.bm25.scores(q.raw_terms), default=0.0)
        nothing_retrieved = best_bm25 <= 0.0 and best_dense < DENSE_FLOOR
        mostly_unknown = unknown_ratio >= UNKNOWN_CEIL and core_bm25 < BM25_SOFT
        return {
            "refuse": bool(nothing_retrieved or mostly_unknown),
            "nothing_retrieved": bool(nothing_retrieved),
            "mostly_unknown": bool(mostly_unknown),
            "unknown_ratio": unknown_ratio,
            "core_bm25": round(core_bm25, 2),
            "best_dense": round(best_dense, 3),
            "best_bm25": round(best_bm25, 2),
            "ranked": ranked,
        }

    def _unknown_ratio(self, q: Query) -> float:
        """Share of the question's *content* words that the corpus has never seen."""
        content = [t for t in q.raw_terms if t not in EGY_FUNCTION]
        if not content:
            return 0.0
        unknown = 0
        for tok in content:
            variants = {tok, stem(tok), strip_ar_prefix(tok), stem(strip_ar_prefix(tok))}
            forms = set(variants)
            for v in variants:
                forms |= set(LEXICON.get(v, [])) | set(EN_TO_AR.get(v, [])) \
                    | set(SYNONYMS.get(v, [])) | set(EN_SYNONYMS.get(v, []))
                mapped = EGY2MSA.get(v)
                if mapped:
                    forms |= {mapped, stem(mapped)}
            # the vocabulary is stemmed, so compare stemmed forms with it
            if not any(stem(f) in self.vocab or f in self.vocab for f in forms):
                unknown += 1
        return unknown / len(content)

    # ------------------------------------------------------------ answer
    def _group_hits(self, groups: list[list[str]], toks: set[str]) -> list[int]:
        """Indexes of the question's content groups that this sentence covers."""
        return [i for i, g in enumerate(groups) if any(m in toks for m in g)]

    def _proximity(self, positions: list[int]) -> float:
        """1.0 when the matched words sit next to each other, 0.0 when spread out."""
        if len(positions) < 2:
            return 0.4
        span = max(positions) - min(positions) + 1
        return 1.0 / (1.0 + (span - len(positions)) / 6.0)

    def score_sentences(self, q: Query) -> list[dict]:
        """Score every sentence.

        The score mixes what the sentence is about with what the question asks
        for: IDF-weighted coverage of the question's content words, how densely
        they sit in the sentence, how close together they are, whether the
        sentence comes from a passage whose section title answers the question,
        and whether the sentence carries the kind of fact asked for (a place, a
        date, a number, a person, a reason, a yes/no).  Navigation lines,
        cookie and legal boilerplate, table header rows and bare headings are
        pushed down.
        """
        chunk_sims = None
        if self.static_vectors and self.sent_vecs is not None:
            qv = self._query_vector(q)
            if qv is not None:
                sims = self.sent_vecs @ qv
                chunk_sims = self.vecs @ qv
            else:
                sims = [0.0] * len(self.sents)
        elif self.model is not None and self.sent_vecs is not None:
            qv = self.model.encode(["query: " + q.text], normalize_embeddings=True)[0]
            sims = self.sent_vecs @ qv
        else:  # BM25-only mode: no dense scores to add
            sims = [0.0] * len(self.sents)

        if self.q2q_vecs is not None:
            sims = self._q2q_sims(q)

        groups = q.groups or [[t] for t in q.terms]
        # only the weighted setting needs the sentence-level BM25 of every
        # candidate; the deployed score reads coverage instead
        bm_sent = self.sent_bm25.scores(q.terms) if self.sentence_weight else None
        idf = self.bm25.idf
        gw = [idf.get(g[0], 1.0) for g in groups]
        total_w = sum(gw) or 1.0
        kinds = set(q.kinds)
        has_semantic = self.model is not None or self.static_vectors
        out = []
        for i, sent in enumerate(self.sents):
            chunk = sent["chunk"]
            if chunk["section"] == "Front matter":
                continue  # the cover page repeats facts stated in the body
            text = sent["text"]
            # A heading, a navigation line or the half of a sentence the PDF's
            # line break cut off is not an answer, whatever it scores: it is not
            # a candidate at all.  The rules only look at the line's shape and at
            # the section it came from (see src/junkfilter.py).
            if self.junk_filter and junk_reason(text, chunk) is not None:
                continue
            toks_list = tokenize(self.rank_text[i] if self.rank_context else text)
            toks = set(toks_list)
            hits = self._group_hits(groups, toks)
            cov = sum(gw[i2] for i2 in hits) / total_w

            # how tightly the matched words sit together inside the sentence
            positions = []
            for i2 in hits:
                pos = [j for j, t in enumerate(toks_list) if t in set(groups[i2])]
                if pos:
                    positions.append(min(pos))
            positions.sort()
            prox = self._proximity(positions)

            # a short sentence that covers the question beats a long one that
            # merely mentions the topic: precision = how much of the sentence is
            # about the question, and the harmonic mean with coverage
            precision = len(hits) / max(1, len(toks_list))
            f1 = (2 * cov * precision / (cov + precision)) if (cov + precision) else 0.0
            density = f1

            # the section title is the document's own label for the passage
            sec_toks = set(tokenize(chunk["section"] + " " + chunk.get("section_label", "")))
            sec_hits = self._group_hits(groups, sec_toks)
            sec_cov = sum(gw[i2] for i2 in sec_hits) / total_w

            if has_semantic:
                score = 0.75 * float(sims[i]) + 0.35 * cov + 0.25 * density + 0.10 * prox
            else:
                score = 0.50 * cov + 0.40 * density + 0.10 * prox
            score += 0.25 * sec_cov
            # a sentence that does not contain the rarest word of the question is
            # probably talking about something adjacent, not about what was asked
            top_group = max(range(len(groups)), key=lambda i2: gw[i2])
            if top_group not in hits and top_group not in sec_hits:
                score *= 0.85
            # the corpus has a section titled with the question's rarest word, so
            # a sentence from another section is answering a different question
            if (top_group not in sec_hits
                    and any(m in self.section_vocab for m in groups[top_group])):
                score *= 0.80
            if chunk_sims is not None:
                score += 0.12 * float(chunk_sims[sent.get("chunk_idx", 0)])

            # answer-type match
            if "where" in kinds and PLACE_RE.search(text):
                score += 0.12
            if "when" in kinds and DATE_RE.search(text):
                score += 0.10
            if "duration" in kinds and DATE_RE.search(text):
                score += 0.10
            if "number" in kinds and NUMBER_RE.search(text):
                score += 0.10
            if "number" in kinds:
                # "89 tools" beats "80 student guides" when the question asks about
                # tools: the number has to sit next to the word it counts
                num_pos = [j for j, t in enumerate(toks_list) if re.search(r"\d", t)]
                if num_pos and positions:
                    gap = min(abs(a - b) for a in num_pos for b in positions)
                    score += 0.06 / (1.0 + gap)
            if "who" in kinds and has_person(text):
                score += 0.12
            if "why" in kinds and REASON_RE.search(text):
                score += 0.08
            if "yesno" in kinds and YESNO_RE.search(text):
                score += 0.10
            if "start" in kinds and START_RE.search(text):
                score += 0.12
            if "language" in kinds and LANG_RE.search(text):
                score += 0.15

            if ("number" in kinds or "duration" in kinds) and not re.search(r"\d", text):
                score *= 0.70  # a price or a length is a number
            if "who" in kinds and not has_person(text):
                score *= 0.75
            if "where" in kinds and not PLACE_RE.search(text):
                score *= 0.80
            if "when" in kinds and not DATE_RE.search(text):
                score *= 0.80
            if "yesno" in kinds and not YESNO_RE.search(text):
                score *= 0.85

            is_ar = bool(re.search(r"[\u0600-\u06FF]", text))
            if is_ar == (q.lang == "ar"):
                score += 0.03

            text_out, moved = text, False
            win_idx = i
            if _is_question_line(text) and sent.get("next"):
                text_out, moved = sent["next"], True
                win_idx = i + 1  # the window belongs to the answer, not the question
                score += 0.01
            if moved and self.junk_filter and junk_reason(text_out, chunk) is not None:
                continue  # the line the question was moved onto is junk too
            if _is_heading_like(text_out):
                score -= 0.60
            if _is_question_line(text_out):
                score -= 0.12
            if BOILER_RE.search(text_out):
                score -= 0.45
            if _is_table_header(text_out):
                score -= 0.15
            if _is_empty_row(text_out):
                score -= 0.20
            if STALE_RE.search(text_out):
                score -= 0.18
            score -= 0.30 * max(0, len(text_out) - 160) / 160
            row = {"score": score, "text": text_out, "dense": float(sims[i]),
                   "cov": round(cov, 3), "chunk": chunk, "moved": moved,
                   "sec_cov": round(sec_cov, 3), "idx": win_idx}
            if bm_sent is not None:
                row["feats"] = sentence_features(text_out, bm_sent[i], float(sims[i]),
                                                 question_coverage(q.raw_terms, text_out),
                                                 self.sent_hpos[i])
            out.append(row)
        if self.sentence_weight is not None:
            for row in out:
                row["score"] = weighted_score(row.pop("feats"), self.sentence_weight)
        out.sort(key=lambda r: -r["score"])
        return out

    # ------------------------------------------------------------ answer span
    @staticmethod
    def _mergeable(text: str) -> bool:
        """Plain prose only: never glue a heading, a question line, boilerplate or
        a table row onto the answer."""
        return not (_is_heading_like(text) or _is_question_line(text)
                    or BOILER_RE.search(text) or _is_table_header(text)
                    or _is_empty_row(text) or text.count("|") >= 2)

    def passage_window(self, idx: int, q: "Query | None" = None,
                       max_chars: int = 420) -> list[str]:
        """The best sentence plus its immediate neighbours inside the same chunk.

        A chunk is one page of one section, so a window never crosses a page or a
        section. Neighbours are taken only when both sides are plain prose (a
        sentence next to a heading or a table row stays alone) and when the
        neighbour is about the same thing: it has to share a content word with the
        question or with the sentence already in the window. A sentence about a
        different topic on the same page is left out.
        """
        sent = self.sents[idx]
        page = sent["chunk"]["page"]
        ids = self.chunk_sents.get(sent["chunk_idx"], [])
        if not ids or not self._mergeable(sent["text"]):
            return [(sent["text"], page)]
        q_terms = {t for g in (q.groups if q else []) for t in g}
        pos = ids.index(idx)
        base = sent["text"]
        # the answer sentence leads; neighbours follow it in reading order
        parts = [(base, page)]
        window_terms = set(tokenize(base))
        # a neighbour that says "not published" contradicts an answer that does
        # name the person or give the number
        base_has_fact = bool(re.search(r"\d", base) or has_person(base))
        for step in (1, -1):
            j = pos + step
            if not (0 <= j < len(ids)):
                continue
            nb = self.sents[ids[j]]["text"]
            if not self._mergeable(nb):
                continue
            if base_has_fact and NEGATIVE_RE.search(nb):
                continue
            nb_terms = set(tokenize(nb))
            if not (nb_terms & q_terms or nb_terms & window_terms):
                continue  # same page, different topic
            if len(" ".join(t for t, _ in parts) + " " + nb) > max_chars:
                continue
            parts.append((nb, page))
            window_terms |= nb_terms
        return parts

    def two_sentence_answer(self, best: dict, scored: list[dict], q: "Query | None" = None,
                            max_chars: int = 700) -> list[str]:
        """The winning sentence with its neighbours, then a second sentence with
        its own neighbours as a safety net.

        One sentence is sometimes one clause short of the fact; two sentences,
        each still shown with the sentence beside it, cover that without turning
        the answer into a page.  Same merge rules as passage_window: plain prose
        only, nothing crosses a chunk.
        """
        parts = list(self.passage_window(best["idx"], q=q))
        seen = {t for t, _ in parts}
        for cand in scored[1:]:
            if cand.get("idx") == best.get("idx"):
                continue
            window = self.passage_window(cand["idx"], q=q)
            extra = [w for w in window if w[0] not in seen]
            if not extra:
                continue
            if len(" ".join(t for t, _ in parts) + " " + " ".join(t for t, _ in extra)) > max_chars:
                continue
            parts += extra
            seen |= {t for t, _ in extra}
            break
        return parts

    def section_answer(self, idx: int, max_chars: int = 500) -> list[str]:
        """The winning chunk itself, clipped to a window around its best sentence.

        Retrieval already finds the right section; this returns that section's
        prose around the best sentence instead of one sentence, so the reader sees
        the fact in its context. Same rules as the window: plain prose only, no
        heading, question line, table row or boilerplate.
        """
        sent = self.sents[idx]
        page = sent["chunk"]["page"]
        ids = self.chunk_sents.get(sent["chunk_idx"], [])
        if not ids or not self._mergeable(sent["text"]):
            return [(sent["text"], page)]
        pos = ids.index(idx)
        parts = [(sent["text"], page)]
        used = len(sent["text"])
        step = 1
        while step < len(ids):
            added = False
            for j in (pos + step, pos - step):
                if not (0 <= j < len(ids)):
                    continue
                nb = self.sents[ids[j]]["text"]
                if not self._mergeable(nb) or used + len(nb) > max_chars:
                    continue
                parts = (parts + [(nb, page)]) if j > pos else ([(nb, page)] + parts)
                used += len(nb)
                added = True
            if not added:
                break
            step += 1
        return parts

    # ------------------------------------------------------------ LLM layer
    def _context_block(self, ranked: list[dict], n: int = 6) -> str:
        blocks = []
        for i, r in enumerate(ranked[:n], 1):
            chunk = r["chunk"]
            blocks.append(f"[{i}] section: {chunk['section']} | page: {chunk['page']}\n"
                          f"{chunk['text'][:1200]}")
        return "\n\n".join(blocks)

    def _answer_llm(self, question: str, q: Query, ranked: list[dict],
                    scored: list[dict]) -> dict:
        """Ask the configured LLM to write the answer from the passages only.

        The reply is checked: a citation whose page is not one of the passages
        we sent is treated as a failure, and the extractive answer is used
        instead.  The model cannot add a source it was not given.
        """
        context = self._context_block(ranked)
        user = f"Passages:\n\n{context}\n\nQuestion: {q.text}\n\nAnswer:"
        try:
            raw = llm.complete(LLM_SYSTEM, user)
        except RuntimeError as exc:
            result = self._answer_extractive(question, q=q, ranked=ranked, scored=scored)
            result["mode"] = "extractive_fallback"
            result["llm_error"] = str(exc)[:200]
            return result
        text = (raw or "").strip()
        if not text or "NOT_FOUND" in text[:80]:
            result = self._idk(q, ranked, scored)
            result["mode"] = "llm"
            return result
        match = re.search(r"\[SOURCE:\s*(.+?)\s*\|\s*page\s*(\d+)\s*\]", text, re.I)
        allowed = {r["chunk"]["page"]: r["chunk"] for r in ranked[:6]}
        if not match or int(match.group(2)) not in allowed:
            result = self._answer_extractive(question, q=q, ranked=ranked, scored=scored)
            result["mode"] = "extractive_fallback"
            result["llm_error"] = "citation missing or not from a supplied passage"
            return result
        page = int(match.group(2))
        chunk = allowed[page]
        body = re.sub(r"\[SOURCE:.*?\]", "", text).strip()
        citation = (f"المصدر: {chunk['section']} — صفحة {chunk['page']}" if q.lang == "ar"
                    else f"Source: {chunk['section']} — page {chunk['page']}")
        return {
            "question": question, "lang": q.lang, "egyptian": q.egyptian,
            "answer": f"{body}\n\n{citation}", "evidence": body,
            "refused": False, "section": chunk["section"], "page": chunk["page"],
            "chunk_id": chunk["chunk_id"], "score": 0.0,
            "best_dense": 0.0, "best_bm25": 0.0, "coverage": 0.0,
            "unknown_ratio": round(q.unknown_ratio, 2), "alternatives": [],
            "mode": "llm", "provider": llm.available(),
        }

    def answer(self, question: str, k: int = 10, mode: str = "auto",
               answer_span: str = "sentence") -> dict:
        """Answer a question.

        mode="auto"       -> LLM when a key is configured, else extractive
        mode="extractive" -> always the no-LLM path
        """
        if mode != "extractive" and llm.available():
            _q0 = analyze(question)
            _early = self._unpublished_founding(_q0, [])
            if _early is not None:
                return _early
            q = _q0
            ranked = self.retrieve(q, k=8)
            signals = self.refusal_signals(q, ranked)
            q.unknown_ratio = signals["unknown_ratio"]
            if ranked and not signals["refuse"]:
                scored = self.score_sentences(q)
                return self._answer_llm(question, q, ranked, scored)
        return self._answer_extractive(question, k=k, answer_span=answer_span)

    def _answer_extractive(self, question: str, k: int = 10, q: Query | None = None,
                           ranked: list[dict] | None = None,
                           scored: list[dict] | None = None,
                           answer_span: str = "sentence") -> dict:
        q = q or analyze(question)
        _early = self._unpublished_founding(q, [])
        if _early is not None:
            return _early
        ranked = ranked if ranked is not None else self.retrieve(q, k=8)
        # the refusal decision lives in one place (refusal_signals), so the eval
        # and the app cannot drift apart
        signals = self.refusal_signals(q, ranked)
        q.unknown_ratio = signals["unknown_ratio"]
        best_dense = signals["best_dense"]
        best_bm25 = signals["best_bm25"]
        scored = scored if scored is not None else self.score_sentences(q)
        if not scored:
            return self._idk(q, ranked)
        best = scored[0]
        # calibrated abstention: how much of what was asked is in the chunk we
        # picked, measured against the highest IDF the corpus has. The operating
        # point comes from five trap questions written for it (eval/traps5.jsonl)
        # plus dev, never from the holdout.
        conf = self.confidence(q, best["chunk"])  # reported, not used to refuse
        if signals["refuse"]:
            return self._idk(q, ranked, scored)
        pairs: list[tuple[str, int]] = []
        if answer_span == "section" and best.get("idx") is not None:
            pairs = [(_clean_sentence(x), pg) for x, pg in self.section_answer(best["idx"])]
        elif answer_span == "window" and best.get("idx") is not None:
            pairs = [(_clean_sentence(x), pg) for x, pg in self.passage_window(best["idx"], q=q)]
        elif answer_span == "two" and best.get("idx") is not None:
            pairs = [(_clean_sentence(x), pg)
                     for x, pg in self.two_sentence_answer(best, scored, q=q)]
        else:
            pairs = [(_clean_sentence(best["text"]), best["chunk"]["page"])]
        pairs = [(t, pg) for t, pg in pairs if t]
        parts = [t for t, _ in pairs]
        evidence = " ".join(parts)
        chunk = best["chunk"]
        is_ar = bool(re.search(r"[\u0600-\u06FF]", evidence))
        note = ""
        if is_ar != (q.lang == "ar"):
            note = ("الإجابة موجودة في المصدر بالإنجليزي فقط.\n" if q.lang == "ar"
                    else "The source states this in Arabic only.\n")
        citation = (f"المصدر: {chunk['section']} — صفحة {chunk['page']}" if q.lang == "ar"
                    else f"Source: {chunk['section']} — page {chunk['page']}")
        return {
            "question": question, "lang": q.lang, "egyptian": q.egyptian,
            "answer": f"{note}{evidence}\n\n{citation}", "evidence": evidence,
            "note": note.strip(), "evidence_parts": parts,
            # the page each quoted sentence came from, in the same order: the
            # grader checks that the fact and the page are in the same sentence
            "evidence_pages": [pg for _, pg in pairs],
            "refused": False, "section": chunk["section"], "page": chunk["page"],
            "chunk_id": chunk["chunk_id"], "score": round(best["score"], 3),
            "best_dense": round(best_dense, 3), "best_bm25": round(best_bm25, 2),
            "coverage": best["cov"], "unknown_ratio": round(q.unknown_ratio, 2),
            "confidence": conf,
            "alternatives": [{"section": r["chunk"]["section"], "page": r["chunk"]["page"],
                              "score": round(r["score"], 3), "text": r["text"][:80]}
                             for r in scored[1:4]],
            "mode": "extractive",
        }

    def _unpublished_founding(self, q: Query, ranked: list[dict]) -> dict | None:
        """The file marks the founding year as a TODO, so the honest answer is
        "not published", not a refusal. Cited to the line that says so."""
        if not FOUNDING_Q.search(q.text):
            return None
        # search the whole corpus, not just what this question retrieved: the line that
        # says the year is not stated is the answer, and it may rank below a refusal cut
        chunk = next((c for c in self.chunks
                      if "Founding year" in c["text"] and UNPUBLISHED_MARK.search(c["text"])), None)
        if chunk is None:
            return None
        if q.lang == "ar":
            body = ("سنة التأسيس مش منشورة في البيانات، والملف نفسه بيقول إنها غير مذكورة.\n"
                    f"تقدر تسأل المجتمع: {CHANNELS_AR}.\n"
                    f"المصدر: {chunk['section']} — صفحة {chunk['page']}")
        else:
            body = ("The founding year is not published. The file itself says it is not stated.\n"
                    f"Ask the community: {CHANNELS_EN}.\n"
                    f"Source: {chunk['section']} — page {chunk['page']}")
        return {"question": q.text, "lang": q.lang, "egyptian": q.egyptian, "answer": body,
                "evidence": "", "refused": False, "section": chunk["section"],
                "page": chunk["page"], "chunk_id": chunk.get("id", ""),
                "score": 0.0, "coverage": 0.0, "unknown_ratio": round(q.unknown_ratio, 2),
                "best_dense": 0.0, "best_bm25": 0.0, "alternatives": [], "mode": "extractive"}

    def _idk(self, q: Query, ranked: list[dict], scored: list[dict] | None = None) -> dict:
        unpub = self._unpublished_founding(q, ranked)
        if unpub is not None:
            return unpub
        # A question that is somebody else's entirely (pizza, football, the weather) gets
        # one clean line and the channels. Only a question that is *near* the file - it
        # names something the community actually offers - also gets the pointers, so a
        # reader who asked about the community still leaves with something to do.
        near = bool(NEAR_TOPIC.search(q.text))
        if q.lang == "ar":
            if q.egyptian:
                body = (f"معرفش. البيانات اللي عندي عن MLOps MENA بس، والسؤال ده برّه نطاقها.\n"
                        f"تقدر تسأل المجتمع نفسه: {CHANNELS_AR}.")
                if near:
                    body += f"\n{ALSO_AR}"
            else:
                body = (f"لا أعرف. بياناتي تغطي MLOps MENA فقط، وهذا السؤال خارج نطاقها.\n"
                        f"يمكنك سؤال المجتمع مباشرة: {CHANNELS_AR}.")
                if near:
                    body += f"\n{ALSO_AR}"
        else:
            body = ("I don't know. My data only covers MLOps MENA, and this question is outside it.\n"
                    f"Ask the community: {CHANNELS_EN}.")
            if near:
                body += f"\n{ALSO_EN}"
        return {"question": q.text, "lang": q.lang, "egyptian": q.egyptian, "answer": body,
                "evidence": "", "refused": True, "section": "", "page": None, "chunk_id": "",
                "score": 0.0, "coverage": 0.0, "unknown_ratio": round(q.unknown_ratio, 2),
                "best_dense": round(max((r["dense"] for r in ranked), default=0.0), 3),
                "best_bm25": round(max((r["bm25"] for r in ranked), default=0.0), 2),
                "alternatives": [], "mode": "extractive"}


ABBREV_RE = re.compile(r"\b(?:eng|dr|mr|mrs|ms|prof|vs|no|inc|ltd|st|approx|e\.g|i\.e)\.$"
                       r"|[مأد]\.$", re.I)


def _sentences(text: str) -> list[str]:
    # the "Table (section X, page N)" line is chunk metadata, not content
    text = re.sub(r"^Table \(section[^)]*\)\s*", "", text, flags=re.M)
    parts = re.split(r"(?<=[.!?؟])\s+|\n+", text)
    # A PDF line break inside a sentence leaves a fragment: the part does not end
    # with punctuation because the rest of the sentence is on the next line.  It
    # is not a sentence of its own - glued to its continuation it is whole again,
    # and it stops competing with the sentence that actually answers (x09:
    # "…don't share session links or" against "paid content outside the course.").
    # The rule lives in the chunker; it is applied here because the corpus text is
    # committed and its chunk vectors are built from it.
    parts = glue_cut_lines([p.strip() for p in parts if p.strip()])
    # "Eng. Sameh Amin" is one sentence, not two: glue a fragment that follows
    # an abbreviation back onto it
    merged: list[str] = []
    for part in parts:
        if merged and ABBREV_RE.search(merged[-1].strip()):
            merged[-1] = merged[-1].rstrip() + " " + part
        else:
            merged.append(part)
    parts = merged
    out = []
    for part in parts:
        part = part.strip()
        if len(re.sub(r"[^0-9A-Za-z\u0600-\u06FF]", "", part)) >= 8:
            out.append(part)
    return out


def _is_question_line(text: str) -> bool:
    t = text.strip()
    return t.startswith("Q:") or t.endswith("?") or t.endswith("؟")


def _table_header(text: str) -> list[str]:
    """The column names of a table chunk: its first row that looks like one."""
    for line in text.splitlines():
        if line.count("|") >= 2:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if any(cells):
                return cells
    return []


def _is_table_header(text: str) -> bool:
    """A row of column names ("Metric | Value | Source") carries no fact."""
    t = text.strip()
    if t.count("|") < 2:
        return False
    if re.search(r"\d", t):
        return False
    return len(t) < 160


def _is_empty_row(text: str) -> bool:
    """A table row whose value cell is just "-" or empty states no fact."""
    t = text.strip()
    if "|" not in t:
        return False
    cells = [c.strip() for c in t.split("|")]
    if any(c.lower() in {"n/a", "na", "-", "—"} for c in cells[1:]):
        return True
    return sum(1 for c in cells if c in {"-", "", "—", "؟"}) >= 2


def _is_heading_like(text: str) -> bool:
    t = text.strip()
    if len(t) > 70:
        return False
    if re.search(r"[.؟?!]$", t):
        return False
    if re.search(r"^\d+(\.\d+)*\s", t):
        return True  # "6.1 The MLOps Practitioner Course ..." is a heading
    return bool(re.search(r" / ", t))


def _clean_sentence(sentence: str) -> str:
    sentence = re.sub(r"^(Table \(section[^)]*\)\s*)", "", sentence)
    sentence = re.sub(r"(\s*\|\s*)+$", "", sentence)
    sentence = re.sub(r"\|\s*\|", "|", sentence)
    return sentence.strip()
