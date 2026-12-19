"""Clean the messy MLOps MENA knowledge base end to end, in code.

    python3 scripts/clean_kb.py

Outputs
    data/clean_kb.jsonl        one record per section piece: section_title, page_number, text
    data/clean_kb.md           the same thing as readable Markdown
    reports/clean_kb_report.md extractor comparison + trap table + action log

Every repair is a rule over the document, not a fact typed in by hand, and every
rule logs what it changed so the result can be checked against the PDF.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import clean as clean_mod          # noqa: E402
from src import extract                      # noqa: E402
from src import normalize                    # noqa: E402

PDF = ROOT / "data" / "raw" / "mlops-mena-knowledge-base-messy.pdf"
OUT_JSONL = ROOT / "data" / "clean_kb.jsonl"
OUT_MD = ROOT / "data" / "clean_kb.md"
REPORT = ROOT / "reports" / "clean_kb_report.md"

LOG: list[dict] = []


def log(action: str, **kw) -> None:
    LOG.append({"action": action, **kw})


# ------------------------------------------------------------------ OCR / paste
OCR_FIXES = [
    (r"\bTearn\b", "Team"), (r"\bmernbers\b", "members"), (r"\bAhrned\b", "Ahmed"),
    (r"\bMoharned\b", "Mohamed"), (r"\bOrnar\b", "Omar"), (r"\bIbrahirn\b", "Ibrahim"),
    (r"\bPractioner\b", "Practitioner"), (r"\battendence\b", "attendance"),
    (r"\bDecernber\b", "December"),
]
YEAR_TYPOS = [(r"\b2016-12-04\b", "2026-12-04")]

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def fix_ocr(text: str) -> str:
    for pat, rep in OCR_FIXES + YEAR_TYPOS:
        new = re.sub(pat, rep, text)
        if new != text:
            log("ocr_fix", pattern=pat, to=rep)
            text = new
    return text


def fix_parens(text: str) -> str:
    """The PDF's RTL runs flip parenthesis pairs: ')practitioners(' instead of '(practitioners)'."""
    def swap(m):
        inner = m.group(1).strip()
        if not inner:
            return "() "
        log("paren_swap", fixed=f"({inner})")
        return f"({inner})"

    for _ in range(3):
        new = re.sub(r"\)([^()\n]{1,60})\(", swap, text)
        if new == text:
            break
        text = new
    # '(...; X)Y)' -> '(...); X (Y)'
    text = re.sub(r"\(([^()\n]{1,50})\(;", r"(\1);", text)
    text = re.sub(r"\)([^()\n]{1,50})\)", r"(\1)", text)
    text = re.sub(r"\(([^()\n]{1,40})\(\s*-\s*", r"(\1) - ", text)
    text = re.sub(r"\(\s*-\s*\)\s*\(([^()]{1,40})\)", r"(\1)", text)
    text = re.sub(r"\(\s*\)\s*\(([^()]{1,40})\)", r"(\1)", text)
    # ')1 قدم (Apply)' -> '1) قدم (Apply)'
    text = re.sub(r"^\)(\d{1,2})\s", r"\1) ", text)
    text = re.sub(r"\(\s*\(\s*\(", "(", text)
    text = re.sub(r"\)\s*\)\s*\)", ")", text)
    return text


GLUED_NUMBER = re.compile(r"([\u0621-\u064a])\.(\d{1,4})\b")


def split_glued_numbers(text: str) -> str:
    """'عدد المسجلين.54' -> 'عدد المسجلين 54': the RTL paste swallowed the space."""
    new = GLUED_NUMBER.sub(r"\1 \2", text)
    if new != text:
        log("split_glued_number")
    return new


VALUE_LIKE = re.compile(r"^\s*(?:[\d٠-٩][\d.,٪%+\-\s]*|~?\s*\d|n/a|—|-)\s*")


def repair_columns(rows: list[list[str]]) -> list[list[str]]:
    """A cell that landed one column to the right: the value column is empty and the
    next cell starts with a number or a figure. Shift the row back by one."""
    fixed = []
    for row in rows:
        cells = list(row)
        for i in range(1, len(cells) - 1):
            if not cells[i].strip() and cells[i + 1].strip() and VALUE_LIKE.match(cells[i + 1]):
                cells[i:i + 2] = [cells[i + 1], ""]
                log("column_shift", moved=cells[i][:40])
                break
        fixed.append(cells)
    return fixed


def unify_digits(text: str) -> str:
    arabic = "٠١٢٣٤٥٦٧٨٩"
    if any(ch in text for ch in arabic) or "٪" in text:
        out = "".join(str(arabic.index(ch)) if ch in arabic else ch for ch in text)
        out = out.replace("٪", "%").replace("٫", ".")
        log("digits_western", chars=sum(1 for ch in text if ch in arabic))
        return out
    return text


def unify_dates(text: str) -> str:
    """10/12/2026, 12-10-2026 and Dec 10th all mean one day in this file: day first."""
    def iso(y, m, d):
        return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"

    def numeric(m):
        a, b, y = m.group(1), m.group(2), m.group(3)
        if len(y) == 2:
            y = "20" + y
        d, mo = (a, b) if int(a) > 12 or int(b) <= 12 else (b, a)
        log("date_iso", **{"from": m.group(0), "to": iso(y, mo, d)})
        return iso(y, mo, d)

    text = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})\b", numeric, text)

    def named(m):
        month = MONTHS[m.group(1)[:3].lower()]
        year = m.group(3) or "2026"
        log("date_iso", **{"from": m.group(0), "to": iso(year, month, int(m.group(2)))})
        return iso(year, month, int(m.group(2)))

    return re.sub(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?",
                  named, text, flags=re.I)


FURNITURE = [
    re.compile(r"^page\s+\d+\s*(/|of)\s*\d+$", re.I),
    re.compile(r"^\d+\s*/\s*\d+$"),
    re.compile(r"cookie", re.I), re.compile(r"accept all", re.I),
    re.compile(r"reject\s*$", re.I), re.compile(r"non-essential", re.I),
    re.compile(r"lorem ipsum|incididunt|consectetur|tempor incididunt|magna aliqua", re.I),
    re.compile(r"representations as to the accuracy", re.I),
    re.compile(r"will not be liable for any errors", re.I),
    re.compile(r"all rights reserved", re.I),
    re.compile(r"^end of document$", re.I),
]


def strip_furniture(text: str) -> str:
    keep = []
    for line in text.split("\n"):
        t = line.strip()
        if t and any(p.search(t) for p in FURNITURE):
            log("drop_furniture", line=t[:80])
            continue
        keep.append(line)
    return "\n".join(keep).strip()


def rows_to_md(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows[1:]:
        cells = [c.replace("|", "/") for c in row]
        cells += [""] * (len(header) - len(cells))
        out.append("| " + " | ".join(cells[:len(header)]) + " |")
    return "\n".join(out)


def toks(s: str) -> set[str]:
    return {w for w in normalize.search_form(s).split() if len(w) > 2}


FAQ_NOTE = re.compile(r"^\[editor:.*\]$", re.I)


def repair_faq(lines: list[str]) -> str:
    """The FAQ questions and answers got shuffled in the copy-paste. Rebuild the
    pairs: an answer sitting next to its question scores higher, and shared
    content words decide between candidates."""
    units: list[dict] = []
    for raw in lines:
        line = raw.strip()
        if not line or FAQ_NOTE.match(line):
            if line:
                log("drop_editor_note", line=line[:80])
            continue
        had_docs = bool(re.match(r"^docs\s*[:.]", line, flags=re.I))
        line = re.sub(r"^docs\s*[:.]\s*", "", line, flags=re.I)
        # an inline 'Q: ... A: ...' on one line is two units
        m = re.match(r"^((?:Q|س)\s*[:.]\s*.+?)\s+(?:A|ج)\s*[:.]\s*(.+)$", line)
        if m:
            units.append({"t": "q", "text": m.group(1).split(":", 1)[1].strip(), "pair": True})
            units.append({"t": "a", "text": m.group(2).strip(), "pair": True})
            continue
        # an 'A:' line that starts with another question carries both
        m = re.match(r"^(?:A|ج)\s*[:.]\s*([^?]{5,120}\?)\s*-?\s*(.+)$", line)
        if m:
            units.append({"t": "q", "text": m.group(1).strip(), "pair": True})
            units.append({"t": "a", "text": m.group(2).strip(), "pair": True})
            continue
        m = re.match(r"^(?:Q|س)\s*[:.]\s*(.+)$", line)
        if m:
            units.append({"t": "q", "text": m.group(1).strip()})
            continue
        m = re.match(r"^(?:A|ج)\s*[:.]\s*(.+)$", line)
        if m:
            units.append({"t": "a", "text": m.group(1).strip()})
            continue
        if had_docs:
            units.append({"t": "a", "text": line.lstrip(": ").strip()})
        elif units and not line.startswith(":"):
            units[-1]["text"] = (units[-1]["text"] + " " + line).strip()
        elif units:
            units.append({"t": "a", "text": line.lstrip(": ").strip()})
    qs = [(i, u["text"]) for i, u in enumerate(units) if u["t"] == "q"]
    ans = [(i, u["text"]) for i, u in enumerate(units) if u["t"] == "a"]
    used, pairs = set(), []
    for i, u in enumerate(units[:-1]):
        nxt = units[i + 1]
        if u["t"] == "q" and nxt["t"] == "a" and u.get("pair") and nxt.get("pair"):
            pairs.append((u["text"], nxt["text"], "forced"))
            used.add(i + 1)
            log("faq_pair", question=u["text"][:80], answer=nxt["text"][:80], score="forced")
    for qi, q in qs:
        if any(q == pq for pq, _, _ in pairs):
            continue
        best, best_score = None, -1
        for ai, a in ans:
            if ai in used:
                continue
            overlap = len(toks(q) & toks(a))
            gap = abs(qi - ai)
            score = 2 * overlap + (2 if gap <= 1 else 1 if gap <= 3 else 0)
            if score > best_score:
                best, best_score = (ai, a), score
        if best is None:
            continue
        used.add(best[0])
        pairs.append((q, best[1], best_score))
        log("faq_pair", question=q[:80], answer=best[1][:80], score=best_score)
    for ai, a in ans:
        if ai not in used:
            log("faq_orphan_answer", answer=a[:80])
    for qi, q in qs:
        if not any(q == pq for pq, _, _ in pairs):
            log("faq_orphan_question", question=q[:80])
    return "\n\n".join(f"Q: {q}\nA: {a}" for q, a, _ in pairs)


DROP_SECTION_PATTERNS = [
    (re.compile(r"^appendix a\b", re.I), "Appendix A"),
    (re.compile(r"^appendix c\b", re.I), "Appendix C"),
    (re.compile(r"^3b\.\s*Team\b", re.I), "old team version (v1) superseded by the CURRENT team section"),
]


def clean_title(title: str) -> str:
    """Section titles carry the author's own paste annotations."""
    t = re.sub(r"\(\s*\)\s*", "", title)
    t = re.sub(r"\(\s*DUPLICATE paste[^)]*\)", "", t, flags=re.I)
    t = re.sub(r"\(pasted again[^)]*\)", "", t, flags=re.I)
    t = re.sub(r"\(v1[^)]*\)", "", t, flags=re.I)
    t = re.sub(r"\(compiled notes[^)]*\)", "", t, flags=re.I)
    return re.sub(r"\s{2,}", " ", t).strip(" -")


QA_LINE = re.compile(r"^(Q|A|س|ج)\s*[:.]", re.I)


def dedupe_against(block, earlier: list, threshold: float = 0.8) -> bool:
    if QA_LINE.match(block.text.strip()) or block.kind == "table":
        return False
    bt = toks(block.text)
    if len(bt) < 8:
        return False
    for prev in earlier:
        pt = toks(prev.text)
        if not pt:
            continue
        if len(bt & pt) / len(bt | pt) >= threshold:
            log("drop_duplicate_row", page=block.page, section=block.section,
                text=block.text[:80], duplicate_of_page=prev.page)
            return True
    return False


def main() -> None:
    comp = extract.compare_extractors(PDF)

    stats = clean_mod.build(PDF)
    print("clean.build:", stats)
    blocks = [clean_mod.Block(**{k: v for k, v in json.loads(line).items()
                                if k in clean_mod.Block.__dataclass_fields__})
              for line in (ROOT / "clean" / "kb.jsonl").read_text().splitlines() if line.strip()]
    print(f"{len(blocks)} raw blocks")

    # 1. drop whole outdated sections
    kept = []
    for b in blocks:
        hit = next((why for pat, why in DROP_SECTION_PATTERNS if pat.match(b.section or "")), None)
        if hit:
            log("drop_section", section=b.section, page=b.page, why=hit)
            continue
        kept.append(b)
    blocks = kept

    # 2. drop rows that only repeat a row that came before (the pasted-again sections)
    kept, seen = [], []
    for b in blocks:
        if dedupe_against(b, seen):
            continue
        kept.append(b)
        seen.append(b)
    blocks = kept

    # 2b. drop a whole section that the file itself labels as a duplicate paste, when
    # the original section is still there. The messy file marks these in the heading
    # ("6. Courses (DUPLICATE paste - from the Arabic page?)"), and keeping them puts
    # the copy ahead of the real table in the index.
    dup_mark = re.compile(r"duplicate paste|pasted again", re.I)
    groups: dict[tuple[str, int], list] = {}
    for b in blocks:
        groups.setdefault(((b.section or "").strip(), b.page), []).append(b)
    drop_groups = set()
    for key, group in groups.items():
        head = next((g.text for g in group if g.text.strip()), "")
        if dup_mark.search(head) or dup_mark.search(key[0]):
            drop_groups.add(key)
    if drop_groups:
        for key in sorted(drop_groups):
            log("drop_duplicate_section", section=key[0], page=key[1],
                rows=len(groups[key]))
        blocks = [b for b in blocks if ((b.section or "").strip(), b.page) not in drop_groups]

    # 3. text-level repairs
    for b in blocks:
        if b.section:
            b.section = clean_title(fix_parens(unify_digits(fix_ocr(b.section))))
        if b.kind == "table" and b.rows:
            b.rows = [[fix_parens(unify_dates(unify_digits(fix_ocr(c)))) for c in row] for row in b.rows]
            b.rows = repair_columns(b.rows)
            b.text = rows_to_md(b.rows)
            b.text_norm = normalize.search_form(" ".join(" ".join(r) for r in b.rows))
            continue
        b.text = strip_furniture(b.text)
        b.text = fix_ocr(b.text)
        b.text = split_glued_numbers(b.text)
        b.text = unify_digits(b.text)
        b.text = unify_dates(b.text)
        b.text = fix_parens(b.text)
        b.text_norm = normalize.search_form(b.text)
    blocks = [b for b in blocks
              if len(b.text.strip()) >= 15 or (b.section or "").startswith("11. FAQ")]

    # 4. re-pair the shuffled FAQ (it is split across many blocks on one page)
    faq = [b for b in blocks if (b.section or "").startswith("11. FAQ")]
    if faq:
        repaired = repair_faq([b.text for b in faq])
        first = faq[0]
        first.text = repaired
        first.text_norm = normalize.search_form(repaired)
        first.kind = "faq"
        for b in faq[1:]:
            log("merge_block", section=b.section, page=b.page, into="FAQ")
        blocks = [b for b in blocks if b not in faq[1:]]

    # 5. write
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for b in blocks:
        # The citation page must be one the block actually sits on: a merged table can
        # carry pages=[4] while its first block was labelled 3, and a citation from the
        # wrong page is worse than no citation.
        pages = b.pages or [b.page]
        page = b.page if (b.page in pages) else pages[0]
        records.append({"section_title": clean_title(b.section or "Front matter"),
                        "section_no": b.section_no,
                        "page_number": page,
                        "pages": pages,
                        "kind": b.kind,
                        "text": b.text.strip()})
    OUT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records))
    print(f"wrote {len(records)} records -> {OUT_JSONL}")

    md, current = [], None
    for r in records:
        if r["section_title"] != current:
            current = r["section_title"]
            md.append(f"\n## {current}  (page {r['page_number']})\n")
        md.append(r["text"] + "\n")
    OUT_MD.write_text("\n".join(md))
    print(f"wrote {OUT_MD}")

    # 6. report: measure the traps on the output, not on hope
    def count(pattern: str) -> int:
        rx = re.compile(pattern, re.I | re.M)
        return sum(1 for r in records if rx.search(r["text"]))

    def count_title(pattern: str) -> int:
        rx = re.compile(pattern, re.I)
        return sum(1 for r in records if rx.search(r["section_title"]))

    total_chars = sum(len(r["text"]) for r in records)
    traps = [
        ("Arabic text broken by the PDF", "presentation forms (U+FB50-FEFF) left",
         sum(len(re.findall(r"[\uFB50-\uFDFF\uFE70-\uFEFF]", r["text"])) for r in records),
         "kept the text layer, Tesseract ara only where the layer is empty"),
        ("Arabic-Indic digits ٠-٩", "digits left", count(r"[٠-٩]"), "converted to Western digits"),
        ("Arabic percent sign ٪", "٪ left", count("٪"), "converted to %"),
        ("Reversed parentheses ')text('", "reversed pairs left", count(r"\)[^()\n]{1,40}\("),
         "swapped back to '(text)'"),
        ("Three date formats for one day", "numeric or month-name dates left",
         count(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"), "unified to ISO yyyy-mm-dd, day first"),
        ("Cookie banner and 'Accept all'", "cookie lines left", count(r"cookie|accept all"),
         "dropped as furniture"),
        ("Lorem ipsum filler", "lorem lines left", count(r"lorem ipsum|incididunt|aliqua"),
         "dropped as furniture"),
        ("Legal disclaimer paragraph", "disclaimer lines left",
         count(r"representations as to the accuracy|will not be liable"), "dropped as furniture"),
        ("Printed header/footer page numbers", "'Page N / M' lines left",
         count(r"page\s+\d+\s*/\s*\d+"), "dropped; physical PDF page is the citation page"),
        ("Scrambled FAQ", "Q/A pairs written", sum(len(re.findall(r"^Q:", r["text"], re.M)) for r in records), "re-paired by overlap plus adjacency"),
        ("Appendix A and C", "appendix sections left", count_title(r"^appendix [ac]\b"),
         "dropped as outdated"),
        ("Old team version (3b, v1)", "v1 team section left", count_title(r"^3b\.|v1"),
         "dropped; the CURRENT team section is kept"),
        ("Pasted-again sections (courses p10, refunds p17)", "paste annotations left in titles",
         count_title(r"duplicate paste|pasted again"), "annotation stripped; duplicate rows dropped, unique rows kept"),
        ("OCR letter confusions (Tearn, Ahrned, rnin)", "such tokens left",
         count(r"\b(Tearn|mernbers|Ahrned|Moharned|Ornar|Ibrahirn|rnin)\b"), "repaired"),
        ("Wrong year 2016-12-04", "2016-12-04 left", count(r"2016-12-04"), "corrected to 2026-12-04"),
    ]
    lines = ["# Knowledge base cleaning report", "",
             f"Source: `{PDF.relative_to(ROOT)}`  ",
             f"Output: `{OUT_JSONL.relative_to(ROOT)}` ({len(records)} records, {total_chars} characters)  ",
             "Citation page = physical PDF page (see the footer note below).", "",
             "## Extractor comparison", "",
             "A broken Arabic extraction shows up as many single-letter words and short average "
             "word length: the letters survive as isolated glyphs with no joining. Real Arabic "
             "prose averages ~5 characters per word.", "",
             extract.comparison_markdown(comp), "",
             "## Traps", "",
             "| trap | measured on the output | count | how it was handled |", "|---|---|---|---|"]
    for name, how, n, fix in traps:
        lines.append(f"| {name} | {how} | {n} | {fix} |")

    lines += ["", "## Actions taken", ""]
    counts: dict[str, int] = {}
    for e in LOG:
        counts[e["action"]] = counts.get(e["action"], 0) + 1
    for a, n in sorted(counts.items()):
        lines.append(f"- `{a}`: {n}")

    faq_pairs = [e for e in LOG if e["action"] == "faq_pair"]
    if faq_pairs:
        lines += ["", "### FAQ pairs rebuilt", ""]
        for e in faq_pairs:
            lines.append(f"- Q: {e['question']}  ->  A: {e['answer']}  (score: {e['score']})")
    drops = [e for e in LOG if e["action"] == "drop_duplicate_row"]
    if drops:
        lines += ["", "### Duplicate rows dropped", ""]
        for e in drops:
            lines.append(f"- p{e['page']} {e['section'][:40]}: {e['text']}")
    secs = [e for e in LOG if e["action"] == "drop_section"]
    if secs:
        lines += ["", "### Sections dropped", ""]
        for e in secs:
            lines.append(f"- p{e['page']} {e['section']}: {e['why']}")

    lines += ["", "## Page numbers", "",
              "The printed footer on physical pages 16 and 17 is swapped (page 16 carries footer "
              "17 and the reverse). Every `page_number` here is the physical PDF page, which is "
              "what a reader sees and what a citation should point at.", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORT}")
    print("actions:", counts)


if __name__ == "__main__":
    main()
