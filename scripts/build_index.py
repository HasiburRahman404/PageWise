"""Make chunks from blocks.json and build the search index.

Usage:
    python scripts/build_index.py

Reads data/processed/blocks.json (run scripts/extract_all.py first), writes
data/processed/chunks.json and the Chroma database in data/index/.
The first run downloads the embedding model (~80 MB).
"""

import sys
import time
from collections import Counter
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import chunker, config, index  # noqa: E402


def main() -> None:
    """Chunk the book, embed the chunks into Chroma and print a short report."""
    start = time.time()
    chunks = chunker.run()
    kinds = Counter(c["kind"] for c in chunks)
    text_words = [c["words"] for c in chunks if c["kind"] == "text"]
    print(f"Chunks: {len(chunks)}  -> {config.CHUNKS_JSON.relative_to(config.ROOT_DIR)}")
    print("  by kind:", dict(kinds))
    print(f"  text chunk words: min {min(text_words)}, avg {sum(text_words) // len(text_words)}, "
          f"max {max(text_words)}")

    print("Embedding chunks into Chroma (first run downloads the model) ...")
    index.build_index(chunks)
    loaded = index.load_index()  # check that it loads back
    print(f"Index ready: {loaded['collection'].count()} chunks in "
          f"{config.INDEX_DIR.relative_to(config.ROOT_DIR)}  ({time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
