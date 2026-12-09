"""Reads the PDF and turns every page into text blocks that know their chapter and section.

P1: text + headings.  P2: tables (rows and columns kept together).
P3: figures (cropped to PNG, labels inside the figure kept as text, description added).
"""

import json
import re
import unicodedata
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
# "Table 3.5.1." at the start of a caption
TABLE_CAPTION_RE = re.compile(r"^Table ((?:\d+|A)\.\d+\.\d+)\.\s*(.*)$")
EXPECTED_TABLES = 15
# Real compound words that the book happens to break at a line end ("long-" / "term").
# For these we keep the hyphen; for all other line-end hyphens we remove it ("re-" + "gression").
KEEP_HYPHEN_WORDS = {"long-term", "high-dimensional", "low-dimensional", "medium-sized"}

# "Figure 7.1.1." at the start of a caption
FIGURE_CAPTION_RE = re.compile(r"^Figure ((?:\d+|A)\.\d+\.\d+)\.\s*(.*)$")
EXPECTED_FIGURES = 18
BODY_TEXT_SIZE = 9.5     # body text is ~10 pt; labels inside figures are smaller (5-9 pt)
FIGURE_PADDING = 4.0     # extra space (pt) around a figure crop
FIGURE_DPI = 200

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


# ---------------------------------------------------------------------------
# P2: tables
# ---------------------------------------------------------------------------

def join_wrapped(first: str, second: str) -> str:
    """Join two pieces of a cell that was wrapped onto two lines."""
    first, second = (first or "").strip(), (second or "").strip()
    if not first:
        return second
    if not second:
        return first
    if first.endswith("–"):  # en dash at a line end: "expectation–" + "maximisation"
        return first + second
    if first.endswith("-"):
        word = (first.split()[-1] + second.split()[0]).lower().strip(",.;")
        if word in KEEP_HYPHEN_WORDS:
            return first + second            # "long-" + "term" -> "long-term"
        return first[:-1] + second           # "re-" + "gression" -> "regression"
    return first + " " + second


def merge_spare_columns(rows: list[list[str]]) -> list[list[str]]:
    """Merge a column that is empty in every row except the header into its left neighbour.

    Example: Table A.1.1 header "Scales" | "to" | ... where "to" got its own column.
    """
    rows = [list(r) for r in rows]
    for col in range(len(rows[0]) - 1, 0, -1):
        if rows[0][col] and all(not r[col] for r in rows[1:]):
            for r in rows:
                r[col - 1] = join_wrapped(r[col - 1], r[col])
                del r[col]
    return rows


def merge_wrapped_rows(rows: list[list[str]]) -> list[list[str]]:
    """Merge rows that are only the second line of a wrapped row into the row above.

    A "real" column is filled in most rows. A row with an empty cell in a real
    column is a continuation line (e.g. "" | "labels" | "new cases" | ...).
    """
    real_cols = [c for c in range(len(rows[0]))
                 if sum(bool(r[c]) for r in rows) > len(rows) / 2]
    merged = [rows[0]]
    for row in rows[1:]:
        if any(not row[c] for c in real_cols):
            merged[-1] = [join_wrapped(a, b) for a, b in zip(merged[-1], row)]
        else:
            merged.append(row)
    return merged


def clean_table(raw_rows: list[list]) -> tuple[list[str], list[list[str]]]:
    """Turn raw find_tables() cells into (header, rows) with wrapped cells fixed."""
    rows = [[" ".join((cell or "").split()) for cell in row] for row in raw_rows]
    rows = merge_spare_columns(rows)
    rows = merge_wrapped_rows(rows)
    return rows[0], rows[1:]


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    """Make a Markdown table (the LLM and the web page can both read it)."""
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"
    lines = [line(header), "|" + "---|" * len(header)]
    lines += [line(r) for r in rows]
    return "\n".join(lines)


def find_table_below(page: pymupdf.Page, caption_bbox: list[float]):
    """Find the table right below a caption (captions are ABOVE tables in this book)."""
    for strategy in ("lines", "text"):
        found = page.find_tables(strategy=strategy).tables
        below = [t for t in found if t.bbox[1] >= caption_bbox[1] - 2]
        if below:
            return min(below, key=lambda t: t.bbox[1] - caption_bbox[3])
    return None


def load_table_fixes(path: Path = config.TABLES_FIX_JSON) -> dict:
    """Read hand-written tables (for tables the code cannot read well)."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def extract_tables(doc: pymupdf.Document, blocks: list[dict]) -> list[dict]:
    """Find every table: link it to its caption, section and page, and clean the cells."""
    fixes = load_table_fixes()
    tables = []
    for block in blocks:
        match = TABLE_CAPTION_RE.match(block["text"]) if block["kind"] == "table_caption" else None
        if not match:
            continue
        number, caption = match.group(1), match.group(2).strip()
        page = doc[block["page"] - 1]
        found = find_table_below(page, block["bbox"])
        bbox = [round(v, 1) for v in found.bbox] if found else None

        if number in fixes:                      # hand-written version wins
            header, rows = fixes[number]["header"], fixes[number]["rows"]
            source = "manual"
        elif found is not None:
            header, rows = clean_table(found.extract())
            source = "auto"
        else:
            header, rows, source = [], [], "missing"

        tables.append({
            "label": f"Table {number}",
            "number": number,
            "caption": caption,
            "chapter": block["chapter"],
            "section": block["section"],
            "page": block["page"],
            "caption_bbox": block["bbox"],
            "bbox": bbox,
            "header": header,
            "rows": rows,
            "markdown": to_markdown(header, rows) if header else "",
            "source": source,
        })
    return tables


def validate_tables(tables: list[dict]) -> list[str]:
    """Return a list of problems (empty list = all good)."""
    problems = []
    if len(tables) != EXPECTED_TABLES:
        problems.append(f"Expected {EXPECTED_TABLES} tables, found {len(tables)}")
    for t in tables:
        if not t["rows"]:
            problems.append(f"{t['label']}: no rows")
        if sum(bool(h) for h in t["header"]) < 2:
            problems.append(f"{t['label']}: header looks wrong {t['header']}")
        if any(len(r) != len(t["header"]) for r in t["rows"]):
            problems.append(f"{t['label']}: rows have a different number of cells than the header")
    return problems


def _inside(inner: list[float], outer: list[float], margin: float = 3.0) -> bool:
    """True if the centre of box `inner` lies inside box `outer` (plus a small margin)."""
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return (outer[0] - margin <= cx <= outer[2] + margin
            and outer[1] - margin <= cy <= outer[3] + margin)


def replace_table_blocks(blocks: list[dict], tables: list[dict]) -> list[dict]:
    """Remove the flat table text from blocks and put ONE table block where the caption was.

    This way the table is not stored twice, and its rows stay together.
    """
    by_caption = {(t["page"], tuple(t["caption_bbox"])): t for t in tables}
    result = []
    for block in blocks:
        table = by_caption.get((block["page"], tuple(block["bbox"])))
        if block["kind"] == "table_caption" and table:
            result.append({
                "id": block["id"],
                "page": table["page"],
                "chapter": table["chapter"],
                "section": table["section"],
                "kind": "table",
                "label": table["label"],
                "text": f"{table['label']}. {table['caption']}\n\n{table['markdown']}",
                "font_size": block["font_size"],
                "bbox": table["bbox"] or block["bbox"],
            })
            continue
        in_a_table = any(t["bbox"] and t["page"] == block["page"] and _inside(block["bbox"], t["bbox"])
                         for t in tables)
        if not in_a_table:
            result.append(block)
    return result


# ---------------------------------------------------------------------------
# P3: figures
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Fix small text problems: combining accents before their letter ("̂y" -> "ŷ")."""
    text = re.sub(r"([\u0300-\u036f])(\w)", r"\2\1", text)  # move the accent after the letter
    return unicodedata.normalize("NFC", " ".join(text.split()))


def section_for_label(number: str, blocks: list[dict]) -> str | None:
    """Find the section of a figure from its number: "3.4.1" -> "3.4 The Bias-Variance ...".

    We need this because some figures float to the next page, after a new heading.
    """
    prefix = number.rsplit(".", 1)[0] + " "          # "3.4 "
    for block in blocks:
        if block["kind"] == "heading" and block["section"].startswith(prefix):
            return block["section"]
    return None


def figure_area(page: pymupdf.Page, caption: dict, page_blocks: list[dict]) -> pymupdf.Rect:
    """Find the figure area: everything drawn between the body text above and the caption.

    Captions are BELOW figures in this book. The top limit is the bottom of the
    nearest body-text block (or heading/table) above the caption.
    """
    above = [b for b in page_blocks
             if b["bbox"][3] <= caption["bbox"][1] + 1 and b["font_size"] >= BODY_TEXT_SIZE]
    top = max([b["bbox"][3] for b in above], default=HEADER_MAX_Y)
    bottom = caption["bbox"][1]

    parts = [d["rect"] for d in page.get_drawings()
             if d["rect"].y0 >= top - 1 and d["rect"].y1 <= bottom + 1]
    parts += [pymupdf.Rect(w[:4]) for w in page.get_text("words")
              if w[1] >= top - 1 and w[3] <= bottom + 1]
    area = pymupdf.Rect(parts[0])
    for rect in parts[1:]:
        area |= rect
    pad = FIGURE_PADDING
    return (area + (-pad, -pad, pad, pad)) & page.rect


def load_figure_descriptions(path: Path = config.FIGURE_DESCRIPTIONS_JSON) -> dict:
    """Read saved figure descriptions (Gemini drafts and my manual fixes)."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def extract_figures(doc: pymupdf.Document, blocks: list[dict]) -> list[dict]:
    """Find every figure: area, PNG name, labels inside it, caption, section and page."""
    descriptions = load_figure_descriptions()
    figures = []
    for block in blocks:
        match = FIGURE_CAPTION_RE.match(block["text"]) if block["kind"] == "figure_caption" else None
        if not match:
            continue
        number, caption = match.group(1), clean_text(match.group(2))
        page = doc[block["page"] - 1]
        page_blocks = [b for b in blocks if b["page"] == block["page"]]
        area = figure_area(page, block, page_blocks)
        embedded = clean_text(page.get_text("text", clip=area, sort=True))
        saved = descriptions.get(number, {})
        figures.append({
            "label": f"Figure {number}",
            "number": number,
            "caption": caption,
            "chapter": block["chapter"],
            "section": section_for_label(number, blocks) or block["section"],
            "page": block["page"],
            "caption_bbox": block["bbox"],
            "bbox": [round(v, 1) for v in area],
            "png": f"data/figures/fig_{number.replace('.', '_')}.png",
            "embedded_text": embedded,
            "description": saved.get("description", ""),
            "reviewed": saved.get("reviewed", False),
            "description_source": saved.get("source", ""),
        })
    return figures


def render_figures(doc: pymupdf.Document, figures: list[dict], dpi: int = FIGURE_DPI) -> None:
    """Save each figure area as a PNG in data/figures/."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for fig in figures:
        page = doc[fig["page"] - 1]
        pixmap = page.get_pixmap(clip=pymupdf.Rect(fig["bbox"]), dpi=dpi)
        pixmap.save(config.ROOT_DIR / fig["png"])


def validate_figures(figures: list[dict]) -> list[str]:
    """Return a list of problems (empty list = all good)."""
    problems = []
    if len(figures) != EXPECTED_FIGURES:
        problems.append(f"Expected {EXPECTED_FIGURES} figures, found {len(figures)}")
    for f in figures:
        if not f["embedded_text"]:
            problems.append(f"{f['label']}: no text found inside the figure")
        if not f["section"][:1].isalnum():
            problems.append(f"{f['label']}: no section")
    return problems


def figure_block_text(fig: dict) -> str:
    """The searchable text of a figure: label, caption, description and the labels inside it."""
    parts = [f"{fig['label']}. {fig['caption']}"]
    if fig["description"]:
        parts.append(f"Description: {fig['description']}")
    parts.append(f"Text inside the figure: {fig['embedded_text']}")
    return "\n\n".join(parts)


def replace_figure_blocks(blocks: list[dict], figures: list[dict]) -> list[dict]:
    """Remove loose figure labels from blocks and put ONE figure block where the caption was."""
    by_caption = {(f["page"], tuple(f["caption_bbox"])): f for f in figures}
    result = []
    for block in blocks:
        fig = by_caption.get((block["page"], tuple(block["bbox"])))
        if block["kind"] == "figure_caption" and fig:
            result.append({
                "id": block["id"],
                "page": fig["page"],
                "chapter": fig["chapter"],
                "section": fig["section"],
                "kind": "figure",
                "label": fig["label"],
                "text": figure_block_text(fig),
                "font_size": block["font_size"],
                "bbox": fig["bbox"],
            })
            continue
        in_a_figure = any(f["page"] == block["page"] and _inside(block["bbox"], f["bbox"], margin=0)
                          for f in figures)
        if not in_a_figure:
            result.append(block)
    return result


def save_json(data, path: Path) -> None:
    """Write data to a JSON file (UTF-8, readable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_all(doc: pymupdf.Document) -> tuple[list[dict], list[dict], list[dict]]:
    """Run every extraction step and return (blocks, tables, figures). Does not write files."""
    blocks = extract_blocks(doc)
    tables = extract_tables(doc, blocks)
    blocks = replace_table_blocks(blocks, tables)
    figures = extract_figures(doc, blocks)
    blocks = replace_figure_blocks(blocks, figures)
    return blocks, tables, figures


def run(pdf_path: Path = config.PDF_PATH) -> list[dict]:
    """Extract everything, render figure PNGs, save the JSON files, return the blocks."""
    doc = open_pdf(pdf_path)
    blocks, tables, figures = extract_all(doc)
    render_figures(doc, figures)
    save_json(blocks, config.BLOCKS_JSON)
    save_json(tables, config.TABLES_JSON)
    save_json(figures, config.FIGURES_JSON)
    return blocks
