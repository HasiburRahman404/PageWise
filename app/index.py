"""Search index: Chroma (vector search) + BM25 (keyword search), merged with Reciprocal Rank Fusion.

Build once with scripts/build_index.py; load at API start-up with load_index().
"""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app import config

RRF_K = 60  # standard constant for Reciprocal Rank Fusion

# Small stop-word list, so BM25 scores on words that carry meaning
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "what", "when",
    "which", "who", "why", "with", "book", "i", "my", "me", "you", "your", "about", "there",
}

# Question words -> the chunk title they point to ("label shortcut").
# A title is a table/figure label, "Worked Example: ..." or "Equation (x.y.z)".
KEYWORD_TITLES = {
    "loan tree": "Figure 7.1.1",
    "loan approval tree": "Figure 7.1.1",
    "house-price model": "Worked Example: Reading a fitted model",
    "house price model": "Worked Example: Reading a fitted model",
    "early stopping figure": "Figure 5.5.1",
    "early stop line": "Figure 5.5.1",
    "roc figure": "Figure 5.3.1",
    "medical test": "Worked Example: A medical test",
    "fraud model": "Worked Example: Why accuracy can mislead",
    "fraud detector": "Worked Example: Why accuracy can mislead",
    "credit model": "Worked Example: Interpreting a credit model",
    "algorithm selection guide": "Table A.1.1",
}
LABEL_RE = re.compile(r"\b(table|figure)\s+((?:\d+|a)\.\d+\.\d+)", re.IGNORECASE)
SECTION_RE = re.compile(r"\bsection\s+((?:\d+|a)\.\d+)\b(?!\.\d)", re.IGNORECASE)
MAX_SECTION_CHUNKS = 3
# "chapter 7", "ch. 7", "chapter A" or "the appendix" (group 1 is empty for "appendix")
CHAPTER_RE = re.compile(r"\b(?:chapter|ch\.?)\s*(\d+|a)\b|\bappendix\b", re.IGNORECASE)
EQUATION_RE = re.compile(r"\b(?:eq\.?|equation)\s*\(?(\d+\.\d+\.\d+)\)?", re.IGNORECASE)


class IndexNotReadyError(Exception):
    """Raised when the index (or chunks.json) is missing or out of date."""


def tokenize(text: str) -> list[str]:
    """Lower-case words for BM25. Keeps "3.5.1" as one token; drops stop words; "scales" -> "scale"."""
    tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", text.lower())
    result = []
    for token in tokens:
        if token in STOP_WORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]  # very simple plural stemming: "algorithms" -> "algorithm"
        result.append(token)
    return result


def default_embedding_function():
    """Chroma's default embedding model: all-MiniLM-L6-v2 (ONNX, CPU, downloads ~80 MB once)."""
    from chromadb.utils import embedding_functions
    return embedding_functions.DefaultEmbeddingFunction()


def _client(index_dir: Path):
    """Open the persistent Chroma database in index_dir."""
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(index_dir), settings=Settings(anonymized_telemetry=False))


def load_chunks(path: Path = config.CHUNKS_JSON) -> list[dict]:
    """Read chunks.json."""
    if not path.exists():
        raise IndexNotReadyError(f"{path} not found. Run scripts/build_index.py.")
    return json.loads(path.read_text(encoding="utf-8"))


def build_index(chunks: list[dict], index_dir: Path = config.INDEX_DIR,
                embedding_function=None) -> None:
    """(Re)create the Chroma collection from the chunks. Uses cosine distance."""
    client = _client(index_dir)
    if config.CHROMA_COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(config.CHROMA_COLLECTION)
    collection = client.create_collection(
        name=config.CHROMA_COLLECTION,
        embedding_function=embedding_function or default_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"], "section": c["section"], "type": c["type"],
                    "label": c["label"]} for c in chunks],
    )


def load_index(index_dir: Path = config.INDEX_DIR, chunks_path: Path = config.CHUNKS_JSON,
               embedding_function=None) -> dict:
    """Load chunks + Chroma collection + a fresh BM25 index. Raises IndexNotReadyError."""
    chunks = load_chunks(chunks_path)
    if not Path(index_dir).exists():
        raise IndexNotReadyError("The book index is not ready. Run scripts/build_index.py.")
    try:
        collection = _client(index_dir).get_collection(
            config.CHROMA_COLLECTION,
            embedding_function=embedding_function or default_embedding_function(),
        )
    except Exception as error:
        raise IndexNotReadyError(f"The book index is not ready ({error}). Run scripts/build_index.py.")
    if collection.count() != len(chunks):
        raise IndexNotReadyError("Index and chunks.json do not match. Run scripts/build_index.py.")
    return {
        "chunks": chunks,
        "by_id": {c["id"]: c for c in chunks},
        "collection": collection,
        "bm25": BM25Okapi([tokenize(c["text"]) for c in chunks]),
    }


def vector_search(index: dict, question: str, k: int) -> list[tuple[str, float]]:
    """Return [(chunk_id, cosine similarity)] for the k most similar chunks."""
    result = index["collection"].query(query_texts=[question], n_results=k)
    ids, distances = result["ids"][0], result["distances"][0]
    return [(chunk_id, 1.0 - dist) for chunk_id, dist in zip(ids, distances)]


def bm25_search(index: dict, question: str, k: int) -> list[tuple[str, float]]:
    """Return [(chunk_id, BM25 score)] for the k best keyword matches (score > 0 only)."""
    scores = index["bm25"].get_scores(tokenize(question))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(index["chunks"][i]["id"], float(scores[i])) for i in ranked if scores[i] > 0]


def label_matches(index: dict, question: str) -> list[str]:
    """Chunk ids that the question names directly ("Table 3.5.1", "loan tree", "equation 2.3.1")."""
    titles = []
    for match in LABEL_RE.finditer(question):
        titles.append(f"{match.group(1).capitalize()} {match.group(2).upper()}")
    for match in EQUATION_RE.finditer(question):
        titles.append(f"Equation ({match.group(1)})")
    lowered = question.lower()
    titles += [title for phrase, title in KEYWORD_TITLES.items() if phrase in lowered]
    ids = []
    for title in titles:
        for chunk in index["chunks"]:
            if chunk["title"] == title and chunk["id"] not in ids:
                ids.append(chunk["id"])

    # "chapter 7" -> that chapter's intro text and its Chapter Summary (chunks never say "chapter 7")
    for match in CHAPTER_RE.finditer(question):
        number = (match.group(1) or "A").upper()
        in_chapter = [c for c in index["chunks"] if c["chapter"].split(" ", 1)[0] == number]
        picked = [c["id"] for c in in_chapter
                  if c["section"] == c["chapter"] or c["kind"] == "summary"]
        if not picked:  # the appendix has no intro and no summary: use its first chunks
            picked = [c["id"] for c in in_chapter][:2]
        ids += [i for i in picked if i not in ids]
    # "section 3.5" -> the first text chunks of that section
    for match in SECTION_RE.finditer(question):
        prefix = match.group(1).upper() + " "
        found = [c["id"] for c in index["chunks"]
                 if c["section"].startswith(prefix) and c["kind"] == "text" and c["id"] not in ids]
        ids += found[:MAX_SECTION_CHUNKS]
    return ids


def book_outline(chunks: list[dict]) -> list[dict]:
    """Chapters -> sections -> first PDF page, in book order (for the web page's contents)."""
    chapters: list[dict] = []
    for chunk in chunks:
        number, _, title = chunk["chapter"].partition(" ")
        if not number or chunk["chapter"] == "Front matter":
            continue
        if not chapters or chapters[-1]["number"] != number:
            chapters.append({"number": number, "title": title, "sections": []})
        match = re.match(r"^((?:\d+|A)\.\d+) (.+)$", chunk["section"])
        sections = chapters[-1]["sections"]
        first_page = min(chunk.get("pages") or [chunk["page"]])  # where the section starts
        if match and not any(s["number"] == match.group(1) for s in sections):
            sections.append({"number": match.group(1), "title": match.group(2), "page": first_page})
        elif match:
            entry = next(s for s in sections if s["number"] == match.group(1))
            entry["page"] = min(entry["page"], first_page)
    return chapters


def rrf_merge(rank_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists."""
    scores: dict[str, float] = {}
    for ranked_ids in rank_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search(index: dict, question: str, top_k: int = config.FINAL_TOP_K) -> dict:
    """Vector top-8 + BM25 top-8 -> RRF -> top 6. Chunks named in the question always come first.

    Returns {"results": [...], "best_similarity": float, "label_matched": bool}.
    Each result: {"chunk", "rrf", "vector_similarity", "bm25", "forced"}.
    """
    vector_hits = vector_search(index, question, config.VECTOR_TOP_K)
    bm25_hits = bm25_search(index, question, config.BM25_TOP_K)
    forced = label_matches(index, question)

    fused = rrf_merge([[cid for cid, _ in vector_hits], [cid for cid, _ in bm25_hits]])
    similarity = dict(vector_hits)
    bm25_score = dict(bm25_hits)

    ordered = forced + [cid for cid in sorted(fused, key=fused.get, reverse=True) if cid not in forced]
    results = [{
        "chunk": index["by_id"][cid],
        "rrf": round(fused.get(cid, 0.0), 5),
        "vector_similarity": round(similarity.get(cid, 0.0), 4),
        "bm25": round(bm25_score.get(cid, 0.0), 3),
        "forced": cid in forced,
    } for cid in ordered[:top_k]]

    return {
        "results": results,
        "best_similarity": round(max(similarity.values(), default=0.0), 4),
        "label_matched": bool(forced),
    }
