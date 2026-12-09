"""Run the full PDF extraction: blocks, tables, figures (+ PNGs).

Usage:
    python scripts/extract_all.py

Writes data/processed/blocks.json, tables.json, figures.json and data/figures/*.png.
"""

import sys
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, extract  # noqa: E402


def main() -> None:
    """Extract everything, check tables and figures, and print a short report."""
    doc = extract.open_pdf()
    blocks, tables, figures = extract.extract_all(doc)
    extract.render_figures(doc, figures)
    extract.save_json(blocks, config.BLOCKS_JSON)
    extract.save_json(tables, config.TABLES_JSON)
    extract.save_json(figures, config.FIGURES_JSON)

    print(f"Blocks:  {len(blocks)}")
    print(f"Tables:  {len(tables)}")
    for t in tables:
        print(f"  {t['label']:<12} p{t['page']:<3} {len(t['rows'])} rows x {len(t['header'])} cols"
              f"  [{t['source']}]  {t['section']}")
    print(f"Figures: {len(figures)}  (PNGs in data/figures/)")
    for f in figures:
        status = "reviewed" if f["reviewed"] else ("draft" if f["description"] else "NO DESCRIPTION")
        print(f"  {f['label']:<13} p{f['page']:<3} [{status:<14}] {f['section']}")

    problems = extract.validate_tables(tables) + extract.validate_figures(figures)
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nAll tables and figures look OK.")


if __name__ == "__main__":
    main()
