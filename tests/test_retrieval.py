"""Retrieval check with the REAL index: Mr. X's 4 questions must find the right chunk in the top 6.

Needs the index: run scripts/build_index.py first (otherwise these tests are skipped).
"""

import pytest

from app import index


@pytest.fixture(scope="module")
def search_index() -> dict:
    """Load the built index, or skip the tests if it does not exist yet."""
    try:
        return index.load_index()
    except index.IndexNotReadyError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("question, expected", [
    ("Which algorithms are slow to scale to big data?", "Table A.1.1"),
    ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "Figure 7.1.1"),
    ("House-price model: 70 m², 5 years old. Price?", "Worked Example: Reading a fitted model"),
    ("Does ridge regression set weights to exactly zero?", "Table 3.5.1"),
])
def test_mr_x_questions_find_the_right_chunk(search_index, question, expected):
    """The chunk that holds the answer is in the top 6."""
    out = index.hybrid_search(search_index, question)
    found = [(r["chunk"]["label"], r["chunk"]["title"]) for r in out["results"]]
    assert any(expected in pair for pair in found), found


def test_not_in_book_question_has_low_similarity(search_index):
    """A question far from the book gets no label match (the pipeline uses this to refuse)."""
    out = index.hybrid_search(search_index, "What is the capital of France?")
    assert out["label_matched"] is False
