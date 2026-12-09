"""Checks that extraction finds the right sections, pages and captions.

P1 tests: headings, sections and page numbers. P2/P3 will add table and figure tests.
"""

import pytest

from app import extract


@pytest.fixture(scope="module")
def blocks() -> list[dict]:
    """Extract the blocks once for all tests in this file."""
    return extract.extract_blocks(extract.open_pdf())


def test_missing_pdf_raises_clear_error(tmp_path):
    """A missing file gives PDFReadError, not a crash."""
    with pytest.raises(extract.PDFReadError):
        extract.open_pdf(tmp_path / "no_such_file.pdf")


def test_heading_count(blocks):
    """41 numbered sections + 9 'Exercises' headings = 50."""
    headings = [b for b in blocks if b["kind"] == "heading"]
    assert len(headings) == 50


@pytest.mark.parametrize("section, page", [
    ("1.1 Defining Machine Learning", 5),
    ("3.2 Fitting by Least Squares", 15),
    ("3.5 Regularisation", 17),
    ("6.1 k-Nearest Neighbours", 29),
    ("7.1 Decision Trees", 33),
    ("A.1 Algorithm Selection Guide", 47),
])
def test_section_starts_on_pdf_page(blocks, section, page):
    """Each section starts on the right PDF page (printed page + 4)."""
    assert (section, page) in extract.list_sections(blocks)


def test_loan_tree_caption_is_in_section_7_1(blocks):
    """Figure 7.1.1 is on PDF page 33, in section 7.1."""
    caption = next(b for b in blocks if b["text"].startswith("Figure 7.1.1."))
    assert caption["page"] == 33
    assert caption["section"] == "7.1 Decision Trees"


def test_house_price_example_on_page_16(blocks):
    """The house-price worked example is on PDF page 16, section 3.2."""
    block = next(b for b in blocks if "intercept of 40" in b["text"])
    assert block["page"] == 16
    assert block["section"] == "3.2 Fitting by Least Squares"


def test_caption_counts(blocks):
    """The book has 15 tables and 18 figures."""
    assert sum(b["kind"] == "table_caption" for b in blocks) == 15
    assert sum(b["kind"] == "figure_caption" for b in blocks) == 18


def test_numbered_formulas(blocks):
    """The 4 numbered equations are found."""
    formulas = [b for b in blocks if b["kind"] == "formula"]
    assert {b["page"] for b in formulas} == {11, 13, 15, 20}


def test_no_header_or_footer_text(blocks):
    """Running headers ('CHAPTER 3 ...') and page numbers are removed."""
    assert not any(b["text"].startswith("CHAPTER") for b in blocks)
    assert not any(b["text"].strip().isdigit() and b["bbox"][1] > 670 for b in blocks)
