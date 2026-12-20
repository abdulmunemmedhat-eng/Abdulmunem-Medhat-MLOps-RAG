"""Cleaning pipeline: extract -> normalise -> drop furniture -> merge tables ->
deduplicate -> flag outdated material -> write clean Markdown/JSONL.

Everything here is code.  No manual edits to the extracted text.  Every action
that removes or rewrites content is written to ``clean/flags.jsonl`` with a
reason, so a reviewer can audit what the pipeline did to the source.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from . import extract
from .normalize import clean_text, normalize_block, search_form

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "raw" / "mlops-mena-knowledge-base-messy.pdf"
OUT = ROOT / "clean"

# ---------------------------------------------------------------------------
# furniture and boilerplate
# ---------------------------------------------------------------------------
FURNITURE_PATTERNS = [
    r"internal-?ish draft",
    r"do not quote",
    r"^page\s*\d+(\s*(/|of)\s*\d+)?$",
    r"^صفحة\s*\d+$",
    r"^\d+\s*/\s*\d+$",
    r"^mlops mena knowledge base",
    r"^ml ?ops mena kb$",
    r"^mlops-mena kb$",
    r"v3 final \(final_v2\)\.docx",
    r"^(academy_export|roadmaps\.csv|team\.md|clubs\.docx|misc\.txt|policies\.html|youtube_scrape\.json)",
    r"^continued on next page",
    r"^\(table continues?\)",
    r"^\(table continued from previous page",
]
FURNITURE_RE = [re.compile(p, re.I) for p in FURNITURE_PATTERNS]

BOILERPLATE_PATTERNS = [
    r"without warranty of any kind",
    r"printed copies are uncontrolled",
    r"merchantability, fitness for a particular purpose",
    r"all trademarks are property of their respective owners",
    r"statistics are provided for informational purposes only",
    r"this paragraph intentionally left verbose",
    r"المعلومات الواردة في هذا المستند لأغراض إعلامية فقط",
    r"we use cookies and similar technologies",
    r"this site uses cookies",
    r"يستخدم هذا الموقع ملفات تعريف الارتباط",
    r"by accessing this website you agree to be bound",
    r"lorem ipsum dolor sit amet",
    r"the materials contained in this website are protected",
    r"reproduction of this material, in whole or in part",
    r"^\s*\[accept all\]",
    r"accept decline",
]
BOILERPLATE_RE = [re.compile(p, re.I) for p in BOILERPLATE_PATTERNS]

HEADING_NUMBERED = re.compile(r"^(\d{1,2})(\.\d{1,2})?[a-z]?\.\s+\S")
# RTL lines put the Arabic title first ("الأسئلة الشائعة 11. FAQ /"), so the
# number can also appear after the title.
HEADING_NUMBERED_INLINE = re.compile(r"(?:^|\s)(\d{1,2})(\.\d{1,2})?[a-z]?\.\s+\S")
HEADING_APPENDIX = re.compile(r"^appendix\s+[a-c]\b", re.I)
HEADING_NAMED = re.compile(
    r"^(founding|channels\s*/|partners|book club|paper club|playlists\s*/|"
    r"notable recent videos|student guides|speakers listed on the academy|"
    r"how paid courses work|code of conduct|consultations|"
    r"current: recordings library|series naming|learning paths|"
    r"founder and directors|the six leads|services)\b", re.I)

OUTDATED_MARKERS = [
    (re.compile(r"\barchived\b", re.I), "the source labels this block ARCHIVED"),
    (re.compile(r"old copy|older copy|older wording", re.I), "the source labels this block an older copy"),
    (re.compile(r"\bsnapshot, older\b", re.I), "the source marks this figure as an older snapshot"),
    (re.compile(r"outdated\?", re.I), "the source itself questions this figure"),
    (re.compile(r"homepage still says|homepage stat is stale", re.I), "the source says the homepage figure is stale"),
    (re.compile(r"duplicate\?", re.I), "the source labels this block a possible duplicate"),
]
DUPLICATE_MARKERS = [
    (re.compile(r"duplicate paste", re.I), "the source labels this block a duplicate paste"),
    (re.compile(r"pasted again", re.I), "the source labels this block a re-paste"),
]


@dataclass
class Block:
    kind: str                     # heading | text | table
    page: int
    text: str
    pages: list[int] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    section: str = ""
    section_no: str = ""
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    text_norm: str = ""
    y: float = 0.0

    def to_json(self) -> dict:
        return {
            "kind": self.kind, "page": self.page, "pages": self.pages or [self.page],
            "section": self.section, "section_no": self.section_no,
            "text": self.text, "text_norm": self.text_norm,
            "rows": self.rows, "flags": self.flags, "reasons": self.reasons,
        }


def _is_furniture(text: str) -> bool:
    t = clean_text(text)
    return any(p.search(t) for p in FURNITURE_RE)


def _is_boilerplate(text: str) -> bool:
    t = clean_text(text)
    return any(p.search(t) for p in BOILERPLATE_RE)


def _is_heading(text: str) -> bool:
    t = clean_text(text)
    if len(t) > 120:
        return False
    if HEADING_NUMBERED.match(t) or HEADING_APPENDIX.match(t):
        return True
    if len(t) <= 90 and HEADING_NUMBERED_INLINE.search(t) and "/" in t:
        return True
    # unnumbered sub-headings must be short labels, not sentences
    if len(t) > 42 or not HEADING_NAMED.match(t):
        return False
    # A heading names a section; it does not open a content line. The notes page
    # writes "PAPER CLUB: #1 KRAG ..." as a note, and read as a heading it turned
    # every later note (academy, capstone deadline, workshop) into paper-club text.
    if t.endswith(":") or re.search(r":\s+\S", t):
        return False
    return True


def _section_of(heading_text: str) -> tuple[str, str]:
    t = clean_text(heading_text)
    m = re.match(r"^(\d{1,2}(?:\.\d{1,2})?[a-z]?)\.", t)
    if m:
        return m.group(1), t
    m = HEADING_NUMBERED_INLINE.search(t)
    if m and len(t) <= 90:
        return m.group(1) + (m.group(2) or ""), t
    m = re.match(r"^(appendix\s+[a-c])", t, re.I)
    if m:
        return m.group(1).title(), t
    return "", t


# ---------------------------------------------------------------------------
# page assembly
# ---------------------------------------------------------------------------
def page_blocks(page, dpi: int = 300) -> list[Block]:
    """Text lines outside tables + tables, ordered top to bottom."""
    tables = extract.tables_by_cell(page, dpi=dpi)
    table_boxes = [t.bbox for t in tables]

    lines = []
    for line in extract._page_lines(page, dpi=dpi):
        words = [w for w in line.words
                 if not any(_inside(w, box) for box in table_boxes)]
        if not words:
            continue
        ar = sum(1 for w in words if w.kind == "ar" for ch in w.text if extract.is_arabic(ch))
        lt = sum(1 for w in words if w.kind == "lt" for ch in w.text if ch.isalpha())
        lines.append(extract.Line(page=line.page, text=extract._render_line(words, rtl=ar >= lt),
                                  words=words))

    blocks: list[Block] = []
    for line in lines:
        blocks.append(Block(kind="text", page=line.page, text=line.text, y=line.y0))
    for tbl in tables:
        blocks.append(Block(kind="table", page=tbl.page, rows=tbl.rows, y=tbl.bbox[1],
                            text=_table_to_text(tbl.rows)))
    blocks.sort(key=lambda b: b.y)
    return blocks


def _inside(word: extract.Word, box, tol: float = 1.0) -> bool:
    return (box[0] - tol <= word.cx <= box[2] + tol and
            box[1] - tol <= word.cy <= box[3] + tol)


def _table_to_text(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = [c or f"col{i+1}" for i, c in enumerate(rows[0])]
    out = [" | ".join(header)]
    for row in rows[1:]:
        cells = []
        for i, cell in enumerate(row):
            name = header[i] if i < len(header) else f"col{i+1}"
            if cell:
                cells.append(f"{name}: {cell}")
        if cells:
            out.append("; ".join(cells))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# table continuation merging
# ---------------------------------------------------------------------------
def _norm_header(cell: str) -> str:
    t = search_form(cell or "")
    t = re.sub(r"\bcont\b|\bcontinued\b", "", t)
    t = re.sub(r"\b(res|resources)\b", "resources", t)
    return t.strip()


def _align_columns(prev_header: list[str], new_header: list[str]) -> list[int] | None:
    """Return, for each column of the new table, the index in the old header."""
    mapping = []
    used = set()
    for cell in new_header:
        key = _norm_header(cell)
        best, best_i = 0, None
        for i, old in enumerate(prev_header):
            if i in used:
                continue
            ok = _norm_header(old)
            score = 0
            if key and ok:
                if key == ok:
                    score = 3
                elif key in ok or ok in key:
                    score = 2
                else:
                    kt, ot = set(key.split()), set(ok.split())
                    if kt & ot:
                        score = 1
            if score > best:
                best, best_i = score, i
        if best_i is not None and best > 0:
            used.add(best_i)
            mapping.append(best_i)
        else:
            mapping.append(-1)
    if sum(1 for m in mapping if m >= 0) >= max(2, len(prev_header) - 1):
        return mapping
    return None


def merge_split_tables(blocks: list[Block], flags: list[dict],
                       continuation: dict | None = None) -> list[Block]:
    """Merge tables that continue on the next page."""
    out: list[Block] = []
    prev_table: Block | None = None
    for block in blocks:
        if block.kind != "table":
            out.append(block)
            if block.kind == "heading":
                prev_table = None
            continue
        if prev_table is not None and _looks_like_continuation(prev_table, block, continuation):
            old_header = prev_table.rows[0]
            new_rows = block.rows
            header_like = _header_like(new_rows[0]) if new_rows else False
            mapping = None
            if header_like:
                mapping = _align_columns(old_header, new_rows[0])
            if mapping:
                body = new_rows[1:]
                remapped = []
                for row in body:
                    new_row = [""] * len(old_header)
                    for j, src in enumerate(mapping):
                        if src >= 0 and j < len(row):
                            new_row[src] = row[j]
                    remapped.append(new_row)
                prev_table.rows.extend(remapped)
                flags.append({"action": "merge_table", "page": block.page,
                              "reason": "table continues from previous page; columns re-aligned by header names",
                              "columns": [old_header[m] if m >= 0 else None for m in mapping]})
            else:
                body = new_rows[1:] if header_like else new_rows
                prev_table.rows.extend(body)
                flags.append({"action": "merge_table", "page": block.page,
                              "reason": "table continues from previous page; header row missing, previous header reused"})
            prev_table.pages = sorted(set(prev_table.pages + [block.page]))
            continue
        out.append(block)
        prev_table = block
    for b in out:
        if b.kind == "table":
            b.text = _table_to_text(b.rows)
    return out


def _header_like(row: list[str]) -> bool:
    if not row:
        return False
    digits = sum(1 for c in row if re.search(r"\d", c or ""))
    return digits == 0 and sum(1 for c in row if c) >= 2


def _looks_like_continuation(prev: Block, nxt: Block, continuation: dict | None = None) -> bool:
    """Only merge when the document says the table continues."""
    if prev.kind != "table" or nxt.kind != "table":
        return False
    if nxt.page != prev.page + 1:
        return False
    if not continuation:
        return False
    return (prev.page in continuation.get("to_next", set())
            or nxt.page in continuation.get("from_prev", set()))


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------
def _shingles(text: str, n: int = 5) -> set:
    toks = search_form(text).split()
    if len(toks) < n:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def dedupe(blocks: list[Block], flags: list[dict], threshold: float = 0.8) -> list[Block]:
    kept: list[Block] = []
    kept_shingles: list[tuple[Block, set]] = []
    for block in blocks:
        if block.kind != "text" or len(block.text) < 80:
            kept.append(block)
            continue
        sh = _shingles(block.text)
        dup_of = None
        for other, osh in kept_shingles:
            if not osh or not sh:
                continue
            jac = len(sh & osh) / len(sh | osh)
            if jac >= threshold:
                dup_of = (other, jac)
                break
        if dup_of:
            block.flags.append("duplicate_dropped")
            block.reasons.append(
                f"near-duplicate ({dup_of[1]:.2f} shingle overlap) of page {dup_of[0].page}")
            flags.append({"action": "drop_duplicate", "page": block.page,
                          "kept_page": dup_of[0].page, "overlap": round(dup_of[1], 3),
                          "text": block.text[:160]})
            continue
        kept.append(block)
        kept_shingles.append((block, sh))
    return kept


# ---------------------------------------------------------------------------
# outdated / duplicate flags
# ---------------------------------------------------------------------------
def flag_outdated(blocks: list[Block], flags: list[dict]) -> None:
    current_section = ""
    for block in blocks:
        if block.kind == "heading":
            current_section = block.text
        if block.kind == "table":
            continue
        for pattern, reason in OUTDATED_MARKERS:
            if pattern.search(block.text):
                block.flags.append("outdated")
                block.reasons.append(reason)
                flags.append({"action": "flag_outdated", "page": block.page,
                              "section": current_section, "reason": reason,
                              "text": block.text[:160]})
                break
        for pattern, reason in DUPLICATE_MARKERS:
            if pattern.search(block.text):
                block.flags.append("suspect_duplicate")
                block.reasons.append(reason)
                flags.append({"action": "flag_duplicate", "page": block.page,
                              "reason": reason, "text": block.text[:160]})
                break


def clean_table_rows(blocks: list[Block], flags: list[dict]) -> None:
    """Drop superseded rows from tables (the source marks them itself)."""
    for block in blocks:
        if block.kind != "table" or len(block.rows) < 2:
            continue
        kept = [block.rows[0]]
        for row in block.rows[1:]:
            joined = " | ".join(c for c in row if c)
            hit = next((reason for pattern, reason in OUTDATED_MARKERS if pattern.search(joined)), None)
            if hit:
                flags.append({"action": "drop_outdated_row", "page": block.page,
                              "reason": hit, "text": joined[:160]})
                block.flags.append("outdated_row_dropped")
                continue
            kept.append(row)
        block.rows = kept
        block.text = _table_to_text(block.rows)
        block.text_norm = search_form(block.text)


def drop_outdated(blocks: list[Block], flags: list[dict]) -> list[Block]:
    """Remove blocks the source itself marks as superseded.

    ``suspect_duplicate`` blocks are kept: in this file they carry Arabic
    content that is not an exact copy of anything else.
    """
    out = []
    for block in blocks:
        if "outdated" in block.flags:
            flags.append({"action": "drop_outdated", "page": block.page,
                          "reason": "; ".join(block.reasons), "text": block.text[:160]})
            continue
        out.append(block)
    return out


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------
def build(pdf_path: Path = PDF, dpi: int = 300, max_pages: int | None = None,
          blocks_cache: Path | None = None) -> dict:
    """Page blocks -> cleaned records.

    blocks_cache keeps the OCR result of each page on disk: a full rebuild then costs
    seconds instead of minutes, and a rule change can be re-applied to the same
    blocks. The cache holds what page_blocks returns, before any cleaning.
    """
    OUT.mkdir(exist_ok=True)
    flags: list[dict] = []
    blocks: list[Block] = []
    if blocks_cache is not None:
        blocks_cache.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            if max_pages and i >= max_pages:
                break
            cached = blocks_cache / f"page{i + 1:02d}.json" if blocks_cache else None
            if cached is not None and cached.exists():
                rows = json.loads(cached.read_text())
                blocks.extend(Block(kind=r["kind"], page=r["page"], text=r["text"],
                                    pages=r.get("pages") or [r["page"]],
                                    rows=r.get("rows") or [], y=r.get("y", 0.0))
                              for r in rows)
                continue
            page_blocks_ = page_blocks(page, dpi=dpi)
            if cached is not None:
                cached.write_text(json.dumps(
                    [{"kind": b.kind, "page": b.page, "text": b.text,
                      "rows": b.rows, "y": b.y} for b in page_blocks_], ensure_ascii=False))
            blocks.extend(page_blocks_)

    # 1. furniture (repeated running heads / footers / page numbers)
    seen: dict[str, set] = {}
    for b in blocks:
        if b.kind != "text":
            continue
        key = re.sub(r"\d+", "#", search_form(b.text))
        seen.setdefault(key, set()).add(b.page)
    continuation = {"to_next": set(), "from_prev": set()}
    kept = []
    for b in blocks:
        if b.kind == "text":
            key = re.sub(r"\d+", "#", search_form(b.text))
            repeated = len(seen.get(key, ())) >= 3
            if re.search(r"continued on next page|\(table continues\)", b.text, re.I):
                continuation["to_next"].add(b.page)
            if re.search(r"table continued from previous page", b.text, re.I):
                continuation["from_prev"].add(b.page)
            if repeated or _is_furniture(b.text):
                flags.append({"action": "drop_furniture", "page": b.page,
                              "reason": "repeated running header/footer" if repeated else "page furniture pattern",
                              "text": b.text[:120]})
                continue
        kept.append(b)
    blocks = kept

    # 2. boilerplate
    kept = []
    for b in blocks:
        if b.kind == "text" and _is_boilerplate(b.text):
            flags.append({"action": "drop_boilerplate", "page": b.page,
                          "reason": "cookie/disclaimer/terms boilerplate",
                          "text": b.text[:120]})
            continue
        kept.append(b)
    blocks = kept

    # 3. normalise
    for b in blocks:
        if b.kind == "text":
            text, norm, log = normalize_block(b.text)
            b.text, b.text_norm = text, norm
            for entry in log:
                flags.append({"action": "normalize", "page": b.page, **entry,
                              "text": b.text[:120]})
        elif b.kind == "table":
            norm_rows = []
            for row in b.rows:
                norm_rows.append([normalize_block(c)[0] if c else "" for c in row])
            b.rows = norm_rows
            b.text = _table_to_text(b.rows)
            b.text_norm = search_form(b.text)

    # 4. merge split tables, then drop superseded table rows
    blocks = merge_split_tables(blocks, flags, continuation)
    clean_table_rows(blocks, flags)

    # 5. headings -> sections
    section, section_no = "", ""
    parent, parent_no = "", ""
    for b in blocks:
        if b.kind == "text" and _is_heading(b.text):
            b.kind = "heading"
            no, title = _section_of(b.text)
            if no:
                parent, parent_no = title, no
                section, section_no = title, no
            elif parent:
                # An unnumbered sub-heading keeps the numbered section it sits in, so
                # the six leads are not filed under a bare "Founder and directors"
                # with no section of their own. The page stays the citation.
                section, section_no = f"{parent} — {title}", parent_no
            else:
                section, section_no = title, no
        b.section, b.section_no = section, section_no

    # 6. dedup + outdated
    blocks = dedupe(blocks, flags)
    flag_outdated(blocks, flags)
    blocks = drop_outdated(blocks, flags)

    # 7. write
    jsonl = OUT / "kb.jsonl"
    with jsonl.open("w") as fh:
        for b in blocks:
            fh.write(json.dumps(b.to_json(), ensure_ascii=False) + "\n")

    (OUT / "flags.jsonl").write_text(
        "\n".join(json.dumps(f, ensure_ascii=False) for f in flags))

    md = OUT / "kb.md"
    md.write_text(to_markdown(blocks))

    stats = {
        "blocks": len(blocks),
        "text_blocks": sum(1 for b in blocks if b.kind == "text"),
        "tables": sum(1 for b in blocks if b.kind == "table"),
        "headings": sum(1 for b in blocks if b.kind == "heading"),
        "flags": len(flags),
        "dropped": sum(1 for f in flags if f["action"].startswith("drop")),
        "merged_tables": sum(1 for f in flags if f["action"] == "merge_table"),
        "outdated_flagged": sum(1 for f in flags if f["action"] == "flag_outdated"),
        "normalizations": sum(1 for f in flags if f["action"] == "normalize"),
    }
    return {"blocks": blocks, "flags": flags, "stats": stats}


def to_markdown(blocks: list[Block]) -> str:
    lines = ["# MLOps MENA knowledge base - cleaned", ""]
    last_page = None
    for b in blocks:
        if b.page != last_page:
            lines.append(f"\n<!-- page {b.page} -->")
            last_page = b.page
        if b.kind == "heading":
            level = "##" if re.match(r"^\d{1,2}\.", b.text) or b.text.lower().startswith("appendix") else "###"
            lines.append(f"\n{level} {b.text}  \n<sub>page {b.page}</sub>\n")
        elif b.kind == "table":
            pages = ", ".join(str(p) for p in (b.pages or [b.page]))
            lines.append(f"\n**Table** (page {pages})")
            if b.rows:
                header = b.rows[0]
                lines.append("| " + " | ".join(header) + " |")
                lines.append("|" + "---|" * len(header))
                for row in b.rows[1:]:
                    cells = [c.replace("|", "/") for c in row]
                    cells += [""] * (len(header) - len(cells))
                    lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        else:
            note = ""
            if b.flags:
                note = f" <!-- flags: {', '.join(b.flags)} -->"
            lines.append(b.text + note + "\n")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    n = None
    if "--pages" in sys.argv:
        n = int(sys.argv[sys.argv.index("--pages") + 1])
    result = build(max_pages=n)
    print(json.dumps(result["stats"], indent=2))
    for f in result["flags"][:40]:
        print(f["action"], f.get("page"), f.get("reason") or f.get("rule"), "|", (f.get("text") or "")[:70])
