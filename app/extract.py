"""Reads the PDF and turns every page into text blocks that know their chapter and section.

Phase P1: text + headings only. Tables (P2) and figures (P3) come later.
"""

import json
import re
from pathlib import Path

import pymupdf

from app import config

# --- Layout facts (checked on this book, page size 504 x 720 pt) ---
HEADER_MAX_Y = 45.0    # running header ("2  CHAPTER 1 WHAT IS ...") sits at y ~ 26
FOOTER_MIN_Y = 675.0   # page number at the bottom sits at y ~ 685
SPACE_GAP = 1.0        # gap (pt) between two spans that means "there is a space here"

# --- Font sizes (checked with a font scan of the whole book) ---
CHAPTER_NUMBER_SIZE = 50.0   # big "7" at the top of a chapter page (59.8 pt)
CHAPTER_TITLE_SIZE = 20.0    # "Trees, Ensembles and ..." (24.8 pt)
SECTION_SIZE = 13.5          # "7.1 Decision Trees" (14.3 pt)

FIRST_BODY_PAGE = 5          # pages 1-4 = cover, preface, contents

# "7.1 Decision Trees", "7.1Decision Trees" or "A.1 Algorithm ..."
SECTION_RE = re.compile(r"^((?:\d+|A)\.\d+)\s*(.*)$")
# numbered equation at the end of a line, e.g. "... P(evidence)  (2.2.1)"
EQUATION_RE = re.compile(r"\((\d+\.\d+\.\d+)\)\s*\.?\s*$")


class PDFReadError(Exception):
    """Raised when the PDF is missing or cannot be read."""


def open_pdf(pdf_path: Path = config.PDF_PATH) -> pymupdf.Document:
    """Open the PDF, or raise PDFReadError with a clear message."""
    if not Path(pdf_path).exists():
        raise PDFReadError(f"PDF not found: {pdf_path}")
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as error:
        raise PDFReadError(f"Cannot open PDF {pdf_path}: {error}") from error
    if doc.page_count == 0:
        raise PDFReadError(f"PDF has no pages: {pdf_path}")
    return doc


def line_text(spans: list[dict]) -> str:
    """Join the spans of one line, adding a space where there is a visible gap."""
    text = ""
    last_x1 = None
    for span in spans:
        piece = span["text"]
        if not piece:
            continue
        x0 = span["bbox"][0]
        gap = (x0 - last_x1) if last_x1 is not None else 0.0
        if text and gap > SPACE_GAP and not text.endswith(" ") and not piece.startswith(" "):
            text += " "
        text += piece
        last_x1 = span["bbox"][2]
    return " ".join(text.split())  # also squeeze double spaces


def read_lines(page: pymupdf.Page) -> list[dict]:
    """Return the text lines of one page (without header and footer) with font info."""
    lines = []
    data = page.get_text("dict", sort=True)
    for block_no, block in enumerate(data["blocks"]):
        if block["type"] != 0:  # 0 = text, 1 = image
            continue
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            x0, y0, x1, y1 = line["bbox"]
            if y1 <= HEADER_MAX_Y or y0 >= FOOTER_MIN_Y:
                continue  # skip running header and page number
            lines.append({
                "block_no": block_no,
                "text": line_text(spans),
                "size": max(s["size"] for s in spans),
                "bold": "Bold" in spans[0]["font"],
                "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            })
    return lines


def merge_same_row(lines: list[dict]) -> list[dict]:
    """Merge big heading pieces that sit on the same row (e.g. "6.1" + "k-Nearest Neighbours")."""
    merged: list[dict] = []
    for line in lines:
        prev = merged[-1] if merged else None
        same_row = prev is not None and abs(prev["bbox"][1] - line["bbox"][1]) < 2.0
        both_big = prev is not None and prev["size"] >= SECTION_SIZE and line["size"] >= SECTION_SIZE
        if same_row and both_big:
            gap = line["bbox"][0] - prev["bbox"][2]
            prev["text"] = prev["text"] + (" " if gap > SPACE_GAP else "") + line["text"]
            prev["bbox"][2] = line["bbox"][2]
        else:
            merged.append(dict(line))
    return merged


def detect_kind(text: str) -> str:
    """Guess what kind of block this is from how its text starts."""
    if re.match(r"^Definition (\d+|A)\.\d+\.\d+", text):
        return "definition"
    if text.startswith("Worked Example:"):
        return "worked_example"
    if text.startswith("Key Idea"):
        return "key_idea"
    if text.startswith("Avoid data leakage"):
        return "warning_box"
    if text.startswith("Chapter Summary"):
        return "summary"
    if re.match(r"^Table (\d+|A)\.\d+\.\d+\.", text):
        return "table_caption"
    if re.match(r"^Figure (\d+|A)\.\d+\.\d+\.", text):
        return "figure_caption"
    if EQUATION_RE.search(text):
        return "formula"
    return "text"


def front_matter_section(page_no: int) -> str:
    """Name of the 'section' for the pages before chapter 1."""
    return {1: "Cover", 2: "Preface"}.get(page_no, "Contents")


def extract_blocks(doc: pymupdf.Document) -> list[dict]:
    """Walk all pages in order and return text blocks with chapter, section and PDF page."""
    blocks: list[dict] = []
    chapter = ""          # e.g. "7 Trees, Ensembles and Support Vector Machines"
    chapter_number = ""   # e.g. "7" or "A"
    section = ""          # e.g. "7.1 Decision Trees"
    title_parts: list[str] = []

    for index, page in enumerate(doc):
        pdf_page = index + 1  # ALWAYS the PDF page (1-48), not the printed page
        lines = merge_same_row(read_lines(page))

        # Group lines into blocks by PyMuPDF block number; headings become their own block.
        current: dict | None = None
        for line in lines:
            text, size = line["text"], line["size"]

            # 1) Chapter number (big "7" or "A")
            if pdf_page >= FIRST_BODY_PAGE and size >= CHAPTER_NUMBER_SIZE:
                chapter_number = text.strip()
                title_parts = []
                current = None
                continue

            # 2) Chapter title (may wrap onto two lines)
            if size >= CHAPTER_TITLE_SIZE and line["bold"]:
                if pdf_page < FIRST_BODY_PAGE:
                    continue  # "Preface" / "Contents" titles / cover title
                title_parts.append(text)
                chapter = f"{chapter_number} " + " ".join(title_parts)
                section = chapter  # intro text before the first x.y section
                current = None
                continue

            # 3) Section heading ("7.1 Decision Trees") or "Exercises"
            if pdf_page >= FIRST_BODY_PAGE and size >= SECTION_SIZE and line["bold"]:
                match = SECTION_RE.match(text)
                if match:
                    section = f"{match.group(1)} {match.group(2)}".strip()
                elif text == "Exercises":
                    section = f"Exercises (Chapter {chapter_number})"
                else:
                    section = text
                blocks.append(_new_block(pdf_page, chapter, section, line, kind="heading"))
                current = None
                continue

            # 4) Normal text: add to the current block, or start a new one
            if current is not None and current["block_no"] == line["block_no"]:
                current["text"] += " " + line["text"]
                current["bbox"] = _union(current["bbox"], line["bbox"])
            else:
                current = _new_block(pdf_page, chapter, section, line, kind="text")
                if pdf_page < FIRST_BODY_PAGE:
                    current["section"] = front_matter_section(pdf_page)
                    current["chapter"] = "Front matter"
                blocks.append(current)

    # Final pass: kind + ids, and drop the internal block_no
    for number, block in enumerate(blocks):
        if block["kind"] != "heading":
            block["kind"] = detect_kind(block["text"])
        block["id"] = f"b{number:04d}"
        block.pop("block_no", None)
    return blocks


def _new_block(page: int, chapter: str, section: str, line: dict, kind: str) -> dict:
    """Make a new block dict from its first line."""
    return {
        "id": "",
        "page": page,
        "chapter": chapter,
        "section": section,
        "kind": kind,
        "text": line["text"],
        "font_size": round(line["size"], 1),
        "bbox": list(line["bbox"]),
        "block_no": line["block_no"],
    }


def _union(a: list[float], b: list[float]) -> list[float]:
    """Smallest box that holds both boxes a and b."""
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def list_sections(blocks: list[dict]) -> list[tuple[str, int]]:
    """Return (section, first PDF page) for every heading, in book order."""
    return [(b["section"], b["page"]) for b in blocks if b["kind"] == "heading"]


def save_blocks(blocks: list[dict], path: Path = config.BLOCKS_JSON) -> None:
    """Write the blocks to JSON (UTF-8, readable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8")


def run(pdf_path: Path = config.PDF_PATH) -> list[dict]:
    """Open the PDF, extract the blocks and save blocks.json."""
    doc = open_pdf(pdf_path)
    blocks = extract_blocks(doc)
    save_blocks(blocks)
    return blocks
