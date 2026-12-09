"""Check search WITHOUT the LLM: is the right chunk in the top 6 for 10 test questions?

Usage:
    python scripts/check_retrieval.py            # the 10 questions below
    python scripts/check_retrieval.py "your question here"
"""

import sys
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import index  # noqa: E402

# (question, what we expect in the top 6: a label/title, or a PDF page)
QUESTIONS = [
    ("Which algorithms are slow to scale to big data?", "Table A.1.1"),
    ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "Figure 7.1.1"),
    ("House-price model: 70 m², 5 years old. Price?", "Worked Example: Reading a fitted model"),
    ("Does ridge regression set weights to exactly zero?", "Table 3.5.1"),
    ("What is data leakage? Give the book's classic example.", 24),
    ("Does Naive Bayes need feature scaling? Does k-NN?", "Table 6.2.1"),
    ("In the ROC figure, which classifier has the higher AUC?", "Figure 5.3.1"),
    ("In the early stopping figure, at about which epoch is the stop line?", "Figure 5.5.1"),
    ("In the medical test example, if the disease affects 10% of people, what fraction of "
     "positive results are true cases?", "Worked Example: A medical test"),
    ("Softmax of scores 2.0, 1.0 and 0.1?", "Worked Example: From scores to probabilities"),
]


def found(results: list[dict], expected) -> int | None:
    """Return the rank (1-6) where the expected chunk was found, or None."""
    for rank, r in enumerate(results, start=1):
        chunk = r["chunk"]
        if isinstance(expected, int) and expected in chunk["pages"]:
            return rank
        if isinstance(expected, str) and expected in (chunk["label"], chunk["title"]):
            return rank
    return None


def show(idx: dict, question: str) -> list[dict]:
    """Print the top 6 for one question and return the results."""
    out = index.hybrid_search(idx, question)
    print(f"\nQ: {question}")
    print(f"   best similarity {out['best_similarity']}  label matched {out['label_matched']}")
    for rank, r in enumerate(out["results"], start=1):
        c = r["chunk"]
        name = c["label"] or c["title"] or c["kind"]
        flag = " (label shortcut)" if r["forced"] else ""
        print(f"   {rank}. {c['id']} p{c['page']:<3} {c['type']:<7} {name[:45]:<45} "
              f"sim={r['vector_similarity']:.3f} bm25={r['bm25']:.2f}{flag}")
    return out["results"]


def main() -> None:
    """Run the 10 questions (or one from the command line) and print the score."""
    idx = index.load_index()
    if len(sys.argv) > 1:
        show(idx, " ".join(sys.argv[1:]))
        return
    passed = 0
    for question, expected in QUESTIONS:
        rank = found(show(idx, question), expected)
        status = f"OK (rank {rank})" if rank else "MISSING"
        print(f"   expected {expected!r}: {status}")
        passed += rank is not None
    print(f"\nRetrieval: {passed}/{len(QUESTIONS)} questions have the right chunk in the top 6.")


if __name__ == "__main__":
    main()
