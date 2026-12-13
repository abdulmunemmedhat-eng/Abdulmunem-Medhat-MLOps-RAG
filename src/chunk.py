"""Chunking: section-aware chunks that keep the section title and page number."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .normalize import search_form

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "clean" / "kb.jsonl"
OUT = ROOT / "clean" / "chunks.jsonl"

MAX_CHARS = 1400      # ~250 tokens: one section paragraph, not a single sentence
MIN_CHARS = 220
MAX_TABLE_CHARS = 1800  # a table stays whole until this, then the header repeats
SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENT_SPLIT.split(text) if p and p.strip()]
    return [p for p in parts if len(p) > 1]


def chunk_text(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    sentences, chunks, cur = split_sentences(text), [], ""
    for sent in sentences:
        if cur and len(cur) + len(sent) + 1 > MAX_CHARS:
            chunks.append(cur.strip())
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur.strip())
    # merge a short tail into the previous chunk
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHARS // 2:
        chunks[-2] = chunks[-2] + " " + chunks.pop()
    return chunks


def build() -> dict:
    blocks = [json.loads(line) for line in CLEAN.read_text().splitlines() if line.strip()]
    chunks: list[dict] = []
    section, section_no = "", ""
    buf: list[dict] = []

    def flush():
        nonlocal buf
        if not buf:
            return
        text = " ".join(b["text"] for b in buf).strip()
        pages = sorted({p for b in buf for p in (b["pages"] or [b["page"]])})
        if len(text) >= 15:
            for piece in chunk_text(text):
                label = section or "Front matter"
                context = f"[Section: {label} | Page: {pages[0]}]"
                chunks.append({
                    "chunk_id": f"c{len(chunks):03d}",
                    "section": label,
                    "section_no": section_no,
                    "page": pages[0],
                    "pages": pages,
                    "kind": "text",
                    "text": piece,
                    "context": context,
                    "text_index": f"{context} {piece}",
                    "text_norm": search_form(f"{context} {piece}"),
                })
        buf = []

    for block in blocks:
        if block["kind"] == "heading":
            flush()
            section_no = block["section_no"] or section_no
            section = block["text"]
            continue
        if block["kind"] == "table":
            flush()
            rows = block["rows"]
            if len(rows) < 2:
                continue
            header = [c or f"col{i+1}" for i, c in enumerate(rows[0])]
            body = rows[1:]
            groups, cur = [], []
            for row in body:
                cur.append(row)
                if sum(len(" | ".join(r)) + 1 for r in cur) > MAX_TABLE_CHARS:
                    groups.append(cur)
                    cur = []
            if cur:
                groups.append(cur)
            for group in groups:
                lines = [" | ".join(header)]
                for row in group:
                    lines.append(" | ".join((row + [""] * len(header))[:len(header)]))
                text = "\n".join(lines)
                label = section or "Front matter"
                context = f"[Section: {label} | Page: {block['page']}]"
                chunks.append({
                    "chunk_id": f"c{len(chunks):03d}",
                    "section": label,
                    "section_no": section_no,
                    "page": block["page"],
                    "pages": block["pages"] or [block["page"]],
                    "kind": "table",
                    "text": text,
                    "context": context,
                    "text_index": f"{context} {text}",
                    "text_norm": search_form(f"{context} {text}"),
                })
            continue
        if buf and buf[-1]["page"] != block["page"]:
            flush()  # never let a chunk span pages: the citation must be exact
        buf.append(block)
    flush()

    OUT.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks))
    return {"chunks": len(chunks),
            "avg_chars": round(sum(len(c["text"]) for c in chunks) / max(1, len(chunks))),
            "with_section": sum(1 for c in chunks if c["section"]),
            "pages": len({c["page"] for c in chunks})}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
