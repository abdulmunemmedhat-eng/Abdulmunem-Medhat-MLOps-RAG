"""Text extraction for the MLOps MENA knowledge base PDF.

The source PDF is dirty on purpose: Arabic and Latin text are mixed inside the
same paragraph and plain-text extraction breaks the Arabic.  This module

1. runs the three extractors the brief asks about (PyMuPDF, pdfplumber,
   pdftotext) and scores how well each one keeps the Arabic intact,
2. builds the text the rest of the pipeline uses: a hybrid that takes Latin
   words, digits and table geometry from the PDF text layer (where they are
   exact) and Arabic words from Tesseract OCR (where the text layer is
   corrupted).

Run `python -m src.extract --compare` for the comparison table.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pymupdf  # PyMuPDF

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
ARABIC_LETTER_RE = re.compile(r"[\u0620-\u064A\u066E-\u06D3\u06FA-\u06FF]")
PRESENTATION_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
BIDI_MARKS_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\u200b\u200c\u200d\ufeff]")
ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
EXTENDED_INDIC = "۰۱۲۳۴۵۶۷۸۹"

ARABIC_PUNCT = "،؛؟٫٬\u06d4"
ARABIC_DIACRITICS_ONLY = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = ROOT / "data" / "raw" / "mlops-mena-knowledge-base-messy.pdf"
TESSDATA = ROOT / "data" / "tessdata"
CACHE = ROOT / "data" / "cache"

# Words that any faithful extraction of this document must contain.  Used as a
# proxy for "did the Arabic survive".
ARABIC_PROBES = [
    "المجتمع", "مهارات", "متاحة", "مهندس", "المنطقة", "التأسيس", "الكورسات",
    "الجلسات", "الشهادات", "الفريق", "المؤسسة", "القادة", "الاسترداد", "الخدمات",
    "القنوات", "الشائعة", "الخريطة", "التسجيلات", "المشتركين", "الفيديوهات",
    "المسجلين", "الشركاء", "الأكاديمية", "يشرحها", "العربى",
]
LATIN_PROBES = [
    "MLOps MENA Community", "roadmap", "academy", "Book Club", "Paper Club",
    "certificate", "refund", "Discord", "YouTube", "InstaPay",
]


def is_arabic(ch: str) -> bool:
    """True for Arabic letters (Arabic-Indic digits count as numbers, not Arabic)."""
    return bool(ARABIC_LETTER_RE.match(ch))


def has_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text))


def has_arabic_letters(text: str) -> bool:
    return bool(ARABIC_LETTER_RE.search(text))


def has_latin(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# 1. The three plain extractors
# --------------------------------------------------------------------------
def extract_pdftotext(pdf_path: Path) -> list[str]:
    out = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf_path), "-"],
        capture_output=True, text=True, check=True,
    ).stdout
    pages = out.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def extract_pymupdf(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text("text") for page in doc]


def extract_pdfplumber(pdf_path: Path) -> list[str]:
    import pdfplumber

    pages = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return pages


# --------------------------------------------------------------------------
# 2. Scoring Arabic integrity
# --------------------------------------------------------------------------
def arabic_metrics(text: str) -> dict:
    tokens = ARABIC_RE.findall(text)
    words = re.findall(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+", text)
    single = [w for w in words if len(w) == 1]
    squeezed = BIDI_MARKS_RE.sub("", text)
    probes = sum(1 for p in ARABIC_PROBES if p in squeezed)
    latin = sum(1 for p in LATIN_PROBES if p.lower() in squeezed.lower())
    return {
        "chars": len(text),
        "arabic_chars": len(tokens),
        "arabic_words": len(words),
        "avg_arabic_word_len": round(sum(len(w) for w in words) / max(1, len(words)), 2),
        "single_letter_word_ratio": round(len(single) / max(1, len(words)), 3),
        "presentation_form_chars": len(PRESENTATION_RE.findall(text)),
        "arabic_probe_hits": f"{probes}/{len(ARABIC_PROBES)}",
        "latin_probe_hits": f"{latin}/{len(LATIN_PROBES)}",
        "_probes": probes,
        "_latin": latin,
    }


def compare_extractors(pdf_path: Path = DEFAULT_PDF) -> dict:
    """Score PyMuPDF, pdfplumber and pdftotext on this file."""
    texts = {
        "pdftotext": "\n".join(extract_pdftotext(pdf_path)),
        "pymupdf": "\n".join(extract_pymupdf(pdf_path)),
        "pdfplumber": "\n".join(extract_pdfplumber(pdf_path)),
    }
    scores = {name: arabic_metrics(t) for name, t in texts.items()}
    return {"scores": scores, "texts": texts}


def comparison_markdown(result: dict) -> str:
    s = result["scores"]
    cols = ["arabic_chars", "arabic_words", "avg_arabic_word_len",
            "single_letter_word_ratio", "presentation_form_chars",
            "arabic_probe_hits", "latin_probe_hits"]
    lines = ["| extractor | " + " | ".join(cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for name, m in s.items():
        lines.append("| " + name + " | " + " | ".join(str(m[c]) for c in cols) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 3. Text-layer words (Latin, digits, geometry)
# --------------------------------------------------------------------------
@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str  # "lt" (Latin/digits from the text layer) or "ar" (OCR)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def _latin_words(page) -> list[Word]:
    """Latin words from the PDF text layer, in reading order per PyMuPDF line.

    Arabic characters are dropped here: their order in the text layer is
    corrupted, so Arabic comes from OCR instead.
    """
    words: list[Word] = []
    data = page.get_text("rawdict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            chars = [c for span in line["spans"] for c in span["chars"]]
            latin = [c for c in chars if not is_arabic(c["c"])]
            if not latin:
                continue
            latin.sort(key=lambda c: c["bbox"][0])
            cur: list[dict] = []
            for ch in latin:
                ch_char = ch["c"]
                zero_width = (ch["bbox"][2] - ch["bbox"][0]) < 0.05
                if ch_char == " ":
                    if cur:
                        words.append(_mkword(cur, "lt"))
                        cur = []
                    continue
                if ch_char in ARABIC_PUNCT or ARABIC_DIACRITICS_ONLY.match(ch_char):
                    # Arabic punctuation and stray marks travel with the OCR
                    # words; keeping the text-layer copies duplicates them
                    continue
                if zero_width:
                    # duplicated glyph (same visual position) - keep the first
                    if cur and abs(ch["bbox"][0] - cur[-1]["bbox"][0]) < 0.4:
                        continue
                cur.append(ch)
            if cur:
                words.append(_mkword(cur, "lt"))
    return words


def _mkword(chars: list[dict], kind: str) -> Word:
    text = "".join(c["c"] for c in chars)
    x0 = min(c["bbox"][0] for c in chars)
    y0 = min(c["bbox"][1] for c in chars)
    x1 = max(c["bbox"][2] for c in chars)
    y1 = max(c["bbox"][3] for c in chars)
    return Word(text=text, x0=x0, y0=y0, x1=x1, y1=y1, kind=kind)


# --------------------------------------------------------------------------
# 4. OCR for Arabic (Tesseract ara), cached per page
# --------------------------------------------------------------------------
def _tess_env() -> dict:
    env = dict(os.environ)
    if TESSDATA.exists():
        env["TESSDATA_PREFIX"] = str(TESSDATA)
    return env


def _arabic_boxes(page) -> list[tuple]:
    """Bounding boxes of Arabic letters in the text layer.

    Used as a mask: OCR only contributes where the text layer already shows
    Arabic, which drops the Arabic-looking garbage Tesseract invents for Latin
    lines.
    """
    boxes = []
    data = page.get_text("rawdict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                for ch in span["chars"]:
                    if is_arabic(ch["c"]):
                        boxes.append(tuple(ch["bbox"]))
    return boxes


def ocr_arabic_words(page, dpi: int = 300, psm: int = 3, cache_dir: Path = CACHE,
                     mask: list[tuple] | None = None) -> list[Word]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"ocr_p{page.number + 1:02d}.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
    else:
        pix = page.get_pixmap(dpi=dpi)
        png = cache_dir / f"p{page.number + 1:02d}.png"
        pix.save(png)
        proc = subprocess.run(
            ["tesseract", str(png), "stdout", "-l", "ara", "--psm", str(psm), "tsv"],
            capture_output=True, text=True, env=_tess_env(),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"tesseract failed on page {page.number + 1}: {proc.stderr[:300]}")
        rows = []
        for line in proc.stdout.splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) != 12 or parts[0] != "5":
                continue
            text = parts[11].strip()
            if not text:
                continue
            try:
                conf = float(parts[10])
            except ValueError:
                continue
            rows.append({"text": text, "x0": int(parts[6]), "y0": int(parts[7]),
                         "w": int(parts[8]), "h": int(parts[9]), "conf": conf})
        cache.write_text(json.dumps(rows, ensure_ascii=False))
        png.unlink(missing_ok=True)
        raw = rows
    scale = 72.0 / dpi
    if mask is None:
        mask = _arabic_boxes(page)
    words = []
    for r in raw:
        if r["conf"] < 25:
            continue
        text = r["text"]
        if not has_arabic_letters(text):
            continue  # digits and Latin come from the text layer, which is exact
        box = (r["x0"] * scale, r["y0"] * scale,
               (r["x0"] + r["w"]) * scale, (r["y0"] + r["h"]) * scale)
        if not _overlaps_any(box, mask):
            continue
        words.append(Word(text, *box, "ar"))
    return words


def _overlaps_any(box: tuple, boxes: list[tuple], tol: float = 1.5) -> bool:
    x0, y0, x1, y1 = box
    for bx0, by0, bx1, by1 in boxes:
        if x0 <= bx1 + tol and bx0 <= x1 + tol and y0 <= by1 + tol and by0 <= y1 + tol:
            return True
    return False


# --------------------------------------------------------------------------
# 5. Hybrid page assembly
# --------------------------------------------------------------------------
@dataclass
class Line:
    page: int
    text: str
    words: list[Word] = field(default_factory=list)

    @property
    def y0(self) -> float:
        return min(w.y0 for w in self.words)

    @property
    def y1(self) -> float:
        return max(w.y1 for w in self.words)


def _cluster_lines(words: list[Word]) -> list[list[Word]]:
    """Group words into visual lines by vertical centre."""
    if not words:
        return []
    words = sorted(words, key=lambda w: (w.cy, w.x0))
    heights = sorted(w.y1 - w.y0 for w in words) or [10.0]
    tol = max(3.0, 0.45 * heights[len(heights) // 2])
    lines: list[list[Word]] = []
    cur: list[Word] = []
    cur_cy = None
    for w in words:
        if cur and abs(w.cy - cur_cy) > tol:
            lines.append(cur)
            cur, cur_cy = [], None
        if not cur:
            cur_cy = w.cy
        cur.append(w)
        cur_cy = sum(x.cy for x in cur) / len(cur)
    if cur:
        lines.append(cur)
    return lines


ARABIC_DIGITS = "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9"


def word_script(w: Word) -> str:
    """Effective script of a token.

    Arabic-Indic digits come from the text layer but belong to the Arabic run;
    leaving them out splits an Arabic sentence into pieces and reverses them.
    """
    if any(is_arabic(ch) or ch in ARABIC_DIGITS for ch in w.text):
        return "ar"
    if not any(ch.isalnum() for ch in w.text):
        return "punct"  # belongs to whichever run surrounds it
    return "lt"


def _runs(words: list[Word]) -> list[tuple[str, list[Word]]]:
    """Split a line's words into maximal same-script runs, left to right."""
    words = sorted(words, key=lambda w: w.x0)
    runs: list[tuple[str, list[Word]]] = []
    for w in words:
        script = word_script(w)
        if script == "punct":
            # stray punctuation joins the run it sits in, so it cannot split an
            # Arabic sentence into pieces that then get reordered
            if runs:
                runs[-1][1].append(w)
            continue
        if runs and runs[-1][0] == script:
            runs[-1][1].append(w)
        else:
            runs.append((script, [w]))
    return runs


def _join_arabic(words: list[Word]) -> str:
    """Join Arabic words right-to-left, without a space where the glyphs touch.

    Tesseract sometimes splits one word in two ("أسيو ط"); the gap between the
    pieces is a fraction of a real word space, so geometry puts it back.
    """
    parts, prev = [], None
    for w in words:
        if prev is None:
            parts.append(w.text)
        else:
            gap = prev.x0 - w.x1
            parts.append(("" if gap < 1.2 else " ") + w.text)
        prev = w
    return "".join(parts).strip()


def _phrases(runs: list[tuple[str, list[Word]]]) -> list[tuple[str, list[tuple[str, list[Word]]]]]:
    """Group runs into phrases.

    A run of the other script that sits *between* two runs of one script belongs
    to that script's phrase: in the line "the goal ... production-grade ML ..."
    the Latin words are inside the Arabic sentence, not a sentence of their own.
    """
    phrases: list[tuple[str, list]] = []
    i = 0
    while i < len(runs):
        script, run = runs[i]
        group = [(script, run)]
        j = i + 1
        # only a short foreign run is a term inside the sentence; a long one is
        # a sentence of its own and must not be swallowed
        while (j + 1 < len(runs) and runs[j][0] != script and runs[j + 1][0] == script
               and len(runs[j][1]) <= 3):
            group.append(runs[j])       # the foreign term
            group.append(runs[j + 1])   # and the rest of the same sentence
            j += 2
        phrases.append((script, group))
        i = j
    return phrases


def _render_line(words: list[Word], rtl: bool | None = None) -> str:
    runs = _runs(words)
    if not runs:
        return ""
    # base direction of the line = script of its first strong character
    base = "rtl"
    for script, run in runs:
        if script == "ar":
            base = "rtl"
            break
        if any(ch.isalpha() for w in run for ch in w.text):
            base = "ltr"
            break
    phrases = _phrases(runs)
    if base == "rtl":
        phrases.sort(key=lambda p: -max(w.x1 for _, r in p[1] for w in r))
    else:
        phrases.sort(key=lambda p: min(w.x0 for _, r in p[1] for w in r))
    out = []
    for script, group in phrases:
        if script == "ar":
            group = sorted(group, key=lambda sr: -max(w.x1 for w in sr[1]))
        else:
            group = sorted(group, key=lambda sr: min(w.x0 for w in sr[1]))
        parts = []
        for sc, run in group:
            if sc == "ar":
                parts.append(_join_arabic(sorted(run, key=lambda w: -w.x0)))
            else:
                parts.append(" ".join(w.text for w in sorted(run, key=lambda w: w.x0)).strip())
        text = " ".join(p for p in parts if p).strip()
        if text:
            out.append(text)
    return " ".join(out)


def _page_lines(page, dpi: int = 300) -> list[Line]:
    words = _latin_words(page) + ocr_arabic_words(page, dpi=dpi)
    lines = []
    for cluster in _cluster_lines(words):
        ar = sum(1 for w in cluster if w.kind == "ar" for ch in w.text if is_arabic(ch))
        lt = sum(1 for w in cluster if w.kind == "lt" for ch in w.text if ch.isalpha())
        lines.append(Line(page=page.number + 1, text=_render_line(cluster, rtl=ar >= lt),
                          words=cluster))
    lines.sort(key=lambda l: (l.y0, min(w.x0 for w in l.words)))
    return lines


def hybrid_pages(pdf_path: Path = DEFAULT_PDF, dpi: int = 300,
                 max_pages: int | None = None) -> list[Line]:
    out: list[Line] = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            if max_pages and i >= max_pages:
                break
            out.extend(_page_lines(page, dpi=dpi))
    return out


# --------------------------------------------------------------------------
# 6. Tables from the text layer (geometry) with Arabic cells filled from OCR
# --------------------------------------------------------------------------
@dataclass
class Table:
    page: int
    bbox: tuple
    rows: list[list[str]]


def tables_by_cell(page, dpi: int = 300) -> list[Table]:
    """Like page_tables but fills Arabic cells from OCR word boxes."""
    try:
        finder = page.find_tables()
    except Exception:
        return []
    ar_words = ocr_arabic_words(page, dpi=dpi, mask=_arabic_boxes(page))
    tables = []
    for tbl in finder.tables:
        grid = []
        for r_i, row in enumerate(tbl.rows):
            cells = []
            for c_i, cell in enumerate(row.cells):
                if cell is None:
                    cells.append("")
                    continue
                rect = pymupdf.Rect(cell)
                inside = [w for w in ar_words
                          if rect.x0 - 1 <= w.cx <= rect.x1 + 1 and rect.y0 - 1 <= w.cy <= rect.y1 + 1]
                ar_text = " ".join(w.text for w in sorted(inside, key=lambda w: -w.x0)).strip()
                base = tbl.extract()[r_i][c_i] if r_i < len(tbl.extract()) else ""
                base = (base or "").strip()
                if ar_text and (has_arabic(base) or not base):
                    cells.append(collapse_ws(f"{base} {ar_text}" if base and not has_arabic(base) else ar_text))
                else:
                    cells.append(collapse_ws(base.replace("\n", " ")))
            grid.append(cells)
        tables.append(Table(page=page.number + 1, bbox=tuple(tbl.bbox), rows=grid))
    return tables


if __name__ == "__main__":
    if "--compare" in sys.argv:
        res = compare_extractors()
        print(comparison_markdown(res))
        out = ROOT / "reports" / "extractor_comparison.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text("# Extractor comparison\n\n" + comparison_markdown(res) + "\n")
        print("\nwrote", out)
    elif "--pages" in sys.argv:
        n = int(sys.argv[sys.argv.index("--pages") + 1])
        for line in hybrid_pages(max_pages=n):
            print(f"[p{line.page}] {line.text}")
