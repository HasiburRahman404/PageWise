"""Debug tool: print what we extracted from some PDF pages.

Usage:
    python scripts/inspect_pages.py               # default pages 6 16 18 27 33 39 47
    python scripts/inspect_pages.py 16 33 47      # only these pages
    python scripts/inspect_pages.py --sections    # list every section with its first page
    python scripts/inspect_pages.py --raw 33      # also show raw lines with font size
"""

import sys
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import extract  # noqa: E402

DEFAULT_PAGES = [6, 16, 18, 27, 33, 39, 47]


def print_page(blocks: list[dict], page: int) -> None:
    """Print every block of one PDF page with its section and kind."""
    print("=" * 90)
    print(f"PDF PAGE {page}   (printed page {page - 4 if page > 4 else '-'})")
    print("=" * 90)
    for block in blocks:
        if block["page"] != page:
            continue
        text = block["text"]
        short = text if len(text) <= 220 else text[:220] + " ..."
        print(f"[{block['id']}] kind={block['kind']:<14} size={block['font_size']:<5} "
              f"section={block['section']}")
        print(f"      {short}")
    print()


def print_raw(page_no: int) -> None:
    """Print raw lines (font size, bold, y) of one page, before grouping."""
    doc = extract.open_pdf()
    lines = extract.merge_same_row(extract.read_lines(doc[page_no - 1]))
    print(f"--- RAW LINES, PDF page {page_no} ---")
    for line in lines:
        bold = "B" if line["bold"] else " "
        print(f"y={line['bbox'][1]:6.1f} size={line['size']:5.1f} {bold} {line['text'][:90]}")
    print()


def main() -> None:
    """Read command-line options and print the requested pages."""
    args = sys.argv[1:]
    blocks = extract.run()  # also writes data/processed/blocks.json
    print(f"Extracted {len(blocks)} blocks. Saved to data/processed/blocks.json\n")

    if "--sections" in args:
        for section, page in extract.list_sections(blocks):
            print(f"p{page:>2}  {section}")
        return

    raw = "--raw" in args
    pages = [int(a) for a in args if a.isdigit()] or DEFAULT_PAGES
    for page in pages:
        if raw:
            print_raw(page)
        print_page(blocks, page)


if __name__ == "__main__":
    main()
