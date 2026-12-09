"""Ask the chatbot from the command line (no web server needed).

Usage:
    python scripts/ask.py                          # Mr. X's 4 questions
    python scripts/ask.py "your question here"     # one question
    python scripts/ask.py --debug "question"       # also show plan, chunks, similarity
"""

import json
import logging
import sys
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import index, pipeline  # noqa: E402

MR_X_QUESTIONS = [
    "Which algorithms are slow to scale to big data?",
    "Loan tree: income above 40k, debt ratio 0.5. Approve?",
    "House-price model: 70 m², 5 years old. Price?",
    "Does ridge regression set weights to exactly zero?",
]


def show(search_index: dict, question: str, debug: bool) -> None:
    """Answer one question and print the result."""
    out = pipeline.answer_question(question, search_index)
    print("=" * 80)
    print("Q:", question)
    print("-" * 80)
    print(out["answer"])
    print("SOURCES:", json.dumps(out["sources"], ensure_ascii=False))
    print(f"({out['latency_ms']} ms, tokens in={out['usage'].get('input_tokens', 0)} "
          f"out={out['usage'].get('output_tokens', 0)})")
    if debug:
        print("DEBUG:", json.dumps(out["debug"], ensure_ascii=False, indent=2))


def main() -> None:
    """Load the index and answer the given question (or Mr. X's four)."""
    logging.basicConfig(level=logging.WARNING)
    args = sys.argv[1:]
    debug = "--debug" in args
    args = [a for a in args if a != "--debug"]
    search_index = index.load_index()
    for question in ([" ".join(args)] if args else MR_X_QUESTIONS):
        show(search_index, question, debug)


if __name__ == "__main__":
    main()
