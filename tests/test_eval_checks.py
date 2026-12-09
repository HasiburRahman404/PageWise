"""Tests for the eval checker itself (so a wrong checker cannot fake a good score)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_eval  # noqa: E402


def test_thirty_questions_with_all_categories():
    """30 questions: 5 text, 5 table, 6 figure, 6 calc, 5 not-in-book, 3 false premise."""
    items = json.loads(run_eval.QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]
    counts = {c: sum(i["category"] == c for i in items) for c in run_eval.CATEGORIES}
    assert counts == {"text": 5, "table": 5, "figure": 6, "calculation": 6, "not_in_book": 5, "false_premise": 3}
    assert len({i["id"] for i in items}) == 30


def test_normalize_handles_special_dashes():
    """gpt-oss writes 'k‑nearest' with a non-breaking hyphen; it must still match 'k-nearest'."""
    assert "k-nearest" in run_eval.normalize("**K‑nearest** neighbours")


def test_check_passes_and_fails_correctly():
    """Keywords AND the right page are needed; not-in-book needs empty sources."""
    item = {"must_include": [["reject"]], "expected_pages": [33], "expect_sources_empty": False}
    good = [{"section": "7.1", "page": 33, "type": "figure", "label": "Figure 7.1.1"}]
    assert run_eval.check(item, "Reject.", good)["passed"]
    assert not run_eval.check(item, "Approve.", good)["passed"]                 # wrong answer
    assert not run_eval.check(item, "Reject.", [{**good[0], "page": 34}])["passed"]  # wrong page
    refuse = {"must_include": [["i don't know"]], "expected_pages": [], "expect_sources_empty": True}
    assert run_eval.check(refuse, "I don't know. The book does not cover this.", [])["passed"]
    assert not run_eval.check(refuse, "I don't know.", good)["passed"]          # sources must be empty


def test_regex_group():
    """'re:\\bc\\b' matches the letter C as a word, not inside other words."""
    assert run_eval.group_matches("tune gamma and c", ["re:\\bc\\b"])
    assert not run_eval.group_matches("tune gamma only", ["re:\\bc\\b"])
