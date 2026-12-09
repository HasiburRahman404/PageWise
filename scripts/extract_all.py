"""Run the full PDF extraction and save data/processed/*.json.

Usage:
    python scripts/extract_all.py
"""

import sys
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, extract  # noqa: E402


def main() -> None:
    """Extract blocks and tables, check the tables, and print a short report."""
    doc = extract.open_pdf()
    blocks, tables = extract.extract_all(doc)
    extract.save_json(blocks, config.BLOCKS_JSON)
    extract.save_json(tables, config.TABLES_JSON)

    print(f"Blocks: {len(blocks)}  -> {config.BLOCKS_JSON.relative_to(config.ROOT_DIR)}")
    print(f"Tables: {len(tables)}  -> {config.TABLES_JSON.relative_to(config.ROOT_DIR)}")
    for t in tables:
        print(f"  {t['label']:<12} p{t['page']:<3} {len(t['rows'])} rows x {len(t['header'])} cols"
              f"  [{t['source']}]  {t['section']}")

    problems = extract.validate_tables(tables)
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nAll tables look OK.")


if __name__ == "__main__":
    main()
