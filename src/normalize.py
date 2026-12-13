"""Normalisation rules for the MLOps MENA knowledge base.

Two outputs per block:

* ``text``      - what a reader sees.  Bidi marks, tatweel and stray diacritics
                  are removed, Arabic-Indic digits become Western digits,
                  numbers/units and unambiguous dates are unified.
* ``text_norm`` - the search form.  Arabic letters are folded (alef/ya/ta
                  marbuta), Latin is lowercased, punctuation is stripped.

Every rewrite that could change meaning (an ambiguous date, a reversed numeral,
a swapped range) is reported in the returned change log instead of being
applied silently.
"""
from __future__ import annotations

import re
import unicodedata

BIDI_AND_INVISIBLES = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")
TATWEEL = "\u0640"
ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
EXTENDED_INDIC = "۰۱۲۳۴۵۶۷۸۹"
INDIC_TRANS = {ord(a): str(i) for i, a in enumerate(ARABIC_INDIC)}
INDIC_TRANS.update({ord(a): str(i) for i, a in enumerate(EXTENDED_INDIC)})

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5,
    "يونيو": 6, "يونيه": 6, "يوليو": 7, "أغسطس": 8, "اغسطس": 8,
    "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
}
DEFAULT_YEAR = 2026  # the knowledge base is a Dec 2026 snapshot


def clean_text(text: str) -> str:
    """Display form: strip invisibles, tatweel and diacritics, tidy spacing."""
    text = unicodedata.normalize("NFC", text)
    text = BIDI_AND_INVISIBLES.sub("", text)
    text = text.replace(TATWEEL, "")
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[\u2018\u2019\u201b]", "'", text)
    text = re.sub(r"[\u201c\u201d\u201e]", '"', text)
    text = re.sub(r"[\u2012\u2013\u2014\u2015]", "-", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([،,.!?;:])", r"\1", text)
    text = re.sub(r"([،,;:])\1+", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+\?", "?", text)
    return text.strip()


def fold_arabic(text: str) -> str:
    """Fold Arabic letters for search: alef/ya/ta-marbuta/hamza variants."""
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    return text


def to_western_digits(text: str) -> str:
    return text.translate(INDIC_TRANS)


def search_form(text: str) -> str:
    text = clean_text(text)
    text = fold_arabic(text)
    text = text.lower()
    text = re.sub(r"[^\w\u0621-\u064a\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --------------------------------------------------------------------------
# numbers and units
# --------------------------------------------------------------------------
_NUM_UNIT = [
    # (pattern, replacement template, description)
    (re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*[Kk]\b(\+?)"), "k_multiplier"),
    (re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+)(?![\d])"), "thousands_sep"),
    (re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:h|hr|hrs)\s*/\s*(?:wk|week)\b", re.I), "hours_per_week"),
    (re.compile(r"(?<![\w.])(\d+)\s*(?:hours?)\s*/\s*week\b", re.I), "hours_per_week_words"),
]


def unify_numbers(text: str, log: list) -> str:
    """Unify numbers and units: 4K+ -> 4000+, 1.2k+ -> 1200+, 5,000 -> 5000."""
    text = to_western_digits(text)

    def k_sub(m):
        value = float(m.group(1).replace(",", ""))
        out = str(int(round(value * 1000))) + (m.group(2) or "")
        log.append({"rule": "k_multiplier", "from": m.group(0), "to": out})
        return out

    for pattern, kind in _NUM_UNIT:
        if kind == "k_multiplier":
            text = pattern.sub(k_sub, text)
        elif kind == "thousands_sep":
            def sep_sub(m):
                out = m.group(1).replace(",", "")
                log.append({"rule": "thousands_sep", "from": m.group(0), "to": out})
                return out
            text = pattern.sub(sep_sub, text)
        elif kind == "hours_per_week":
            def hpw(m):
                out = f"{m.group(1)} hours/week"
                log.append({"rule": "unit_hours_per_week", "from": m.group(0), "to": out})
                return out
            text = pattern.sub(hpw, text)
        elif kind == "hours_per_week_words":
            def hpw2(m):
                out = f"{m.group(1)} hours/week"
                if m.group(0) != out:
                    log.append({"rule": "unit_hours_per_week", "from": m.group(0), "to": out})
                return out
            text = pattern.sub(hpw2, text)
    # currency: "EGP 5,000" / "5000 EGP" / "5,000 جنيه"
    text = re.sub(r"(?<!\d)(\d{3,6})\s*(?:EGP|ج\.م|جنيه)", r"\1 EGP", text)
    text = re.sub(r"EGP\s*(\d{3,6})", r"\1 EGP", text)
    # ranges with a dash: "10 - 15" -> "10-15"
    text = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)", "-", text)
    return text


def fix_ranges(text: str, log: list) -> str:
    """Swap descending ranges such as '15-10 hours' (a reversed numeral run)."""
    def sub(m):
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            log.append({"rule": "reversed_range", "from": m.group(0), "to": f"{b}-{a}"})
            return f"{b}-{a}"
        return m.group(0)
    return re.sub(r"(?<![\d.-])(\d{1,3})-(\d{1,3})(?![\d.-])", sub, text)


def fix_leading_zero_numbers(text: str, log: list) -> str:
    """'0004' is a reversed '4000': numbers in this file are never zero-padded."""
    def sub(m):
        digits = m.group(1)
        if len(digits) >= 3 and digits.startswith("0") and not digits.startswith("0."):
            fixed = digits[::-1].lstrip("0") or "0"
            log.append({"rule": "reversed_numeral", "from": digits, "to": fixed})
            return fixed
        return digits
    return re.sub(r"(?<![\d.,])(0\d{2,})(?![\d.,])", sub, text)


# --------------------------------------------------------------------------
# dates
# --------------------------------------------------------------------------
_DATE_PATTERNS = [
    # 2026-12-04
    (re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)"), "iso"),
    # 10/12/2026, 09-12-2026, 10.09.2026
    (re.compile(r"(?<!\d)(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})(?!\d)"), "dmy_or_mdy"),
    # Dec 10th, 2026 / 10 December 2026 / 28 Sep 2026 / Sept 12th / Dec 8th
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z\u0600-\u06FF]{3,10})\.?,?\s*(\d{4})?"), "d_month_y"),
    (re.compile(r"\b([A-Za-z\u0600-\u06FF]{3,10})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})?"), "month_d_y"),
    # Arabic: ١٠ ديسمبر ٢٠٢٦ handled above once digits are westernised
]


def _month_number(name: str) -> int | None:
    key = name.lower().strip(".")
    if key in MONTHS:
        return MONTHS[key]
    for k, v in MONTHS.items():
        if key.startswith(k) and len(key) >= 3:
            return v
    return None


def unify_dates(text: str, log: list) -> str:
    """Rewrite unambiguous dates as ISO 8601 and report the ambiguous ones."""
    # day Month year
    def dmy(m):
        day, month_name, year = m.group(1), m.group(2), m.group(3)
        month = _month_number(month_name)
        if not month:
            return m.group(0)
        year = int(year) if year else DEFAULT_YEAR
        iso = f"{year:04d}-{month:02d}-{int(day):02d}"
        log.append({"rule": "date_to_iso", "from": m.group(0), "to": iso,
                    "inferred_year": year if not m.group(3) else None})
        return iso + (" " if m.group(0)[-1].isspace() else "")

    # Latin month names are safe to rewrite.  Arabic date phrases are left as
    # written: OCR returns their words in a partly reversed order, so rewriting
    # them produced wrong dates (13 December came out as 7 December once).
    def dmy_latin(m):
        if re.search(r"[\u0600-\u06FF]", m.group(2)):
            log.append({"rule": "arabic_date_kept", "from": m.group(0),
                        "note": "Arabic date phrase left as written (word order from OCR is unreliable)"})
            return m.group(0)
        return dmy(m)

    text = _DATE_PATTERNS[2][0].sub(dmy_latin, text)
    text = _DATE_PATTERNS[3][0].sub(dmy_latin, text)

    # dd/mm/yyyy: unambiguous when the day part is > 12
    def numeric(m):
        a, sep, b, year = m.group(1), m.group(2), m.group(3), m.group(4)
        a_i, b_i = int(a), int(b)
        if a_i > 12 and b_i <= 12:
            iso = f"{year}-{b_i:02d}-{a_i:02d}"
            log.append({"rule": "date_to_iso", "from": m.group(0), "to": iso})
            return iso
        if b_i > 12 and a_i <= 12:  # month-first
            iso = f"{year}-{a_i:02d}-{b_i:02d}"
            log.append({"rule": "date_to_iso", "from": m.group(0), "to": iso})
            return iso
        log.append({"rule": "ambiguous_date_kept", "from": m.group(0),
                    "note": "day-first would be "
                            f"{year}-{b_i:02d}-{a_i:02d}, month-first {year}-{a_i:02d}-{b_i:02d}"})
        return m.group(0)

    text = _DATE_PATTERNS[1][0].sub(numeric, text)
    return text


def normalize_block(text: str) -> tuple[str, str, list]:
    """Return (display_text, search_text, change_log)."""
    log: list = []
    out = clean_text(text)
    out = fix_leading_zero_numbers(out, log)
    out = unify_numbers(out, log)
    out = fix_ranges(out, log)
    out = unify_dates(out, log)
    out = clean_text(out)
    return out, search_form(out), log
