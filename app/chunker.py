"""Turns extracted blocks into search chunks.

Rules:
- Stand-alone chunks (never split, never merged with others): each table, each figure,
  each worked example (title + body), each formula (its sentence + the clean formula),
  each chapter summary, and each chapter's exercises.
- Normal text: paragraphs, definitions and Key Idea boxes are grouped in book order
  inside ONE section until about 250-350 words (hard max 450). A paragraph or a
  definition is never cut in half.
- Every chunk starts with a header line, e.g.
  "[Section 3.5 Regularisation | PDF page 18 | Table 3.5.1]".
"""

import json
import re
from pathlib import Path

from app import config

TARGET_WORDS = 350     # stop adding text when a chunk would grow past this ...
MIN_WORDS = 250        # ... unless it is still shorter than this
HARD_MAX_WORDS = 450   # never go past this

SKIP_SECTIONS = {"Cover", "Contents"}      # no answers there, only page numbers
SENTENCE_END = (".", "?", "!", ":", "”", '"', ")")
EQUATION_NUMBER_RE = re.compile(r"\((\d+\.\d+\.\d+)\)\s*\.?\s*$")


def word_count(text: str) -> int:
    """Count words (split on spaces)."""
    return len(text.split())


def load_formulas(path: Path = config.FORMULAS_JSON) -> dict:
    """Read the hand-checked clean formulas (keys like "2.2.1")."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def is_equation_fragment(block: dict) -> bool:
    """True for a broken equation line, e.g. the numerator of Bayes' theorem on p11."""
    return block["kind"] == "text" and block["font_size"] >= 10.3 and "=" in block["text"]


def make_units(blocks: list[dict], formulas: dict) -> list[dict]:
    """Group blocks into 'units': the smallest pieces we never split.

    A unit has: kind, section, chapter, pages, texts, title, label, equation, alone.
    alone=True means the unit becomes its own chunk.
    """
    units: list[dict] = []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        kind = block["kind"]

        if block["section"] in SKIP_SECTIONS or kind == "heading":
            i += 1
            continue
        if is_equation_fragment(block) and i + 1 < len(blocks) and blocks[i + 1]["kind"] == "formula":
            i += 1  # broken numerator line; the clean formula replaces it
            continue

        if kind == "formula":
            # Attach the clean formula to the unit just before it (its definition or sentence).
            number_match = EQUATION_NUMBER_RE.search(block["text"])
            number = number_match.group(1) if number_match else ""
            clean = formulas.get(number, {})
            line = (f"Formula ({number}) {clean.get('name', '')}: {clean['formula']}"
                    if clean else block["text"])
            if units and units[-1]["section"] == block["section"]:
                target = units[-1]
            else:
                target = _new_unit(block, "formula")
                target["texts"] = []
                units.append(target)
            target["texts"].append(line)
            target.update(kind="formula", alone=True, equation=number,
                          title=f"Equation ({number})")
            _add_page(target, block["page"])
            i += 1
            continue

        if kind in ("worked_example", "summary"):
            unit = _new_unit(block, kind)
            unit["alone"] = True
            if kind == "worked_example":
                unit["title"] = block["text"]                   # "Worked Example: A medical test"
                followers = blocks[i + 1:i + 2]                 # the box body is the next block
            else:
                unit["title"] = f"Chapter Summary ({block['chapter']})"   # names its chapter
                followers = []
                for nxt in blocks[i + 1:]:                      # bullets until the next heading
                    if nxt["kind"] == "heading":
                        break
                    followers.append(nxt)
            for nxt in followers:
                unit["texts"].append(nxt["text"])
                _add_page(unit, nxt["page"], word_count(nxt["text"]))
            units.append(unit)
            i += 1 + len(followers)
            continue

        if block["section"].startswith("Exercises"):
            if units and units[-1]["kind"] == "exercises" and units[-1]["section"] == block["section"]:
                units[-1]["texts"].append(block["text"])
                _add_page(units[-1], block["page"], word_count(block["text"]))
            else:
                unit = _new_unit(block, "exercises")
                unit.update(alone=True, title="Exercises")
                units.append(unit)
            i += 1
            continue

        unit = _new_unit(block, kind)
        if kind in ("table", "figure"):
            unit.update(alone=True, title=block["label"], label=block["label"])
        units.append(unit)
        i += 1
    return units


def _new_unit(block: dict, kind: str) -> dict:
    """Start a unit from one block."""
    return {
        "kind": kind,
        "section": block["section"],
        "chapter": block["chapter"],
        "pages": [block["page"]],
        "texts": [block["text"]],
        "title": "",
        "label": block.get("label", ""),
        "equation": "",
        "alone": False,
        "page_words": {block["page"]: word_count(block["text"])},
    }


def _add_page(unit: dict, page: int, words: int = 0) -> None:
    """Remember another PDF page that this unit touches (and how many of its words are there)."""
    if page not in unit["pages"]:
        unit["pages"].append(page)
    unit.setdefault("page_words", {})
    unit["page_words"][page] = unit["page_words"].get(page, 0) + words


def main_page(group: dict) -> int:
    """The PDF page that holds most of the chunk's words (for a chunk that spans 2 pages)."""
    page_words = group.get("page_words") or {}
    if len(group["pages"]) == 1 or not page_words:
        return group["pages"][0]
    return max(group["pages"], key=lambda p: page_words.get(p, 0))


def continues_on_next_page(current: dict, unit: dict) -> bool:
    """True if `unit` starts on a later page than the open group ends.

    We then start a new chunk, so every chunk's PDF page is exact (evaluation T4: the dropout
    definition is on p41 but its old chunk started on p40). Exception: a paragraph cut by the
    page break (the group's last text does not end a sentence) stays in the same chunk.
    """
    if unit["pages"][0] <= current["pages"][-1]:
        return False
    return current["texts"][-1].rstrip().endswith(SENTENCE_END)


def group_units(units: list[dict]) -> list[dict]:
    """Merge normal text units of the same section into chunks of ~250-350 words.

    A stand-alone unit (table, figure, ...) in the middle of a section does not close the
    open text group, so the text before and after a table can still share one chunk.
    A new page starts a new chunk (unless a paragraph continues there), so pages stay exact.
    """
    groups: list[dict] = []
    current: dict | None = None
    for unit in units:
        words = word_count(" ".join(unit["texts"]))
        if unit["alone"]:
            groups.append(unit)
            continue
        if (current is not None and current["section"] == unit["section"]
                and not continues_on_next_page(current, unit)):
            total = current["words"] + words
            if total <= TARGET_WORDS or (current["words"] < MIN_WORDS and total <= HARD_MAX_WORDS):
                current["texts"].extend(unit["texts"])
                current["words"] = total
                for page in unit["pages"]:
                    _add_page(current, page, unit["page_words"].get(page, 0))
                continue
        current = dict(unit, kind="text", texts=list(unit["texts"]), pages=list(unit["pages"]),
                       words=words, page_words=dict(unit["page_words"]))
        groups.append(current)
    return groups


def chunk_type(kind: str) -> str:
    """Map our kind to the API source type: text | table | figure | formula."""
    return kind if kind in ("table", "figure", "formula") else "text"


def header_line(group: dict) -> str:
    """Header that helps both search and the LLM, e.g. "[Section 7.1 ... | PDF page 33 | Figure 7.1.1]"."""
    pages = group["pages"]
    page_text = f"PDF page {pages[0]}" if len(pages) == 1 else f"PDF pages {pages[0]}-{pages[-1]}"
    parts = [f"Section {group['section']}", page_text]
    if group["title"]:
        parts.append(group["title"])
    return "[" + " | ".join(parts) + "]"


def make_chunks(blocks: list[dict], formulas: dict | None = None) -> list[dict]:
    """Blocks -> chunks with id, text, type, label, section, chapter, page, pages, kind, title, equation."""
    formulas = load_formulas() if formulas is None else formulas
    groups = group_units(make_units(blocks, formulas))
    chunks = []
    for number, group in enumerate(groups):
        body = "\n".join(group["texts"])
        chunks.append({
            "id": f"c{number:03d}",
            "text": header_line(group) + "\n" + body,
            "type": chunk_type(group["kind"]),
            "label": group["label"] if group["kind"] in ("table", "figure") else "",
            "section": group["section"],
            "chapter": group["chapter"],
            "page": main_page(group),           # PDF page with most of the chunk's words
            "pages": group["pages"],
            "kind": group["kind"],
            "title": group["title"],
            "equation": group["equation"],
            "words": word_count(body),
        })
    return chunks


def run() -> list[dict]:
    """Read blocks.json, make chunks, save chunks.json, return the chunks."""
    blocks = json.loads(config.BLOCKS_JSON.read_text(encoding="utf-8"))
    chunks = make_chunks(blocks)
    config.CHUNKS_JSON.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    return chunks
