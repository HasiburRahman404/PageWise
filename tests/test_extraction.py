"""Checks that extraction finds the right sections, pages and captions.

P1: headings, sections and page numbers.  P2: tables.  P3: figures.
"""

import pytest

from app import extract


@pytest.fixture(scope="module")
def blocks() -> list[dict]:
    """Extract the blocks once for all tests in this file."""
    return extract.extract_blocks(extract.open_pdf())


@pytest.fixture(scope="module")
def extracted() -> tuple[list[dict], list[dict], list[dict]]:
    """Run the full extraction: (blocks, tables, figures)."""
    return extract.extract_all(extract.open_pdf())


@pytest.fixture(scope="module")
def figures(extracted) -> dict[str, dict]:
    """Figures by number, e.g. figures["7.1.1"]."""
    return {f["number"]: f for f in extracted[2]}


@pytest.fixture(scope="module")
def tables(extracted) -> dict[str, dict]:
    """Tables by number, e.g. tables["3.5.1"]."""
    return {t["number"]: t for t in extracted[1]}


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


# ---------------------------------------------------------------------------
# P2: tables
# ---------------------------------------------------------------------------

EXPECTED_TABLE_PAGES = {
    "1.2.1": 6, "1.3.1": 7, "2.3.1": 13, "3.5.1": 18, "4.4.1": 22,
    "5.3.1": 25, "5.3.2": 26, "5.5.1": 28, "6.1.1": 30, "6.2.1": 31,
    "7.2.1": 35, "7.3.1": 36, "8.2.1": 40, "9.3.1": 46, "A.1.1": 47,
}


def test_fifteen_tables_on_the_right_pages(tables):
    """All 15 tables are found, each on its PDF page."""
    assert {n: t["page"] for n, t in tables.items()} == EXPECTED_TABLE_PAGES


def test_tables_pass_validation(extracted):
    """No table has an empty header, no rows, or ragged rows."""
    assert extract.validate_tables(extracted[1]) == []


def test_ridge_lasso_table(tables):
    """Table 3.5.1: header + 5 rows; only lasso sets weights exactly to zero."""
    t = tables["3.5.1"]
    assert t["header"] == ["", "Ordinary least squares", "Ridge", "Lasso"]
    assert len(t["rows"]) == 5
    zero_row = next(r for r in t["rows"] if r[0] == "Sets weights exactly to zero")
    assert zero_row[1:] == ["no", "no", "yes"]
    assert t["section"] == "3.5 Regularisation"


def test_algorithm_guide_table(tables):
    """Table A.1.1: wrapped cells merged; k-NN and kernel SVM are the slow ones."""
    t = tables["A.1.1"]
    assert t["header"] == ["Algorithm", "Interpretability", "Needs scaling",
                           "Scales to big data", "Best suited for"]
    assert len(t["rows"]) == 8
    slow = [r[0] for r in t["rows"] if r[3] == "slow"]
    assert slow == ["k-nearest neighbours", "Kernel SVM"]
    assert t["rows"][0][0] == "Linear / logistic regression"


def test_wrapped_cells_are_joined(tables):
    """'Reinforcement' row of 1.3.1 is one row; 'long-term' keeps its hyphen."""
    rows = {r[0]: r for r in tables["1.3.1"]["rows"]}
    assert list(rows) == ["Supervised", "Unsupervised", "Reinforcement", "Self-supervised"]
    assert rows["Reinforcement"][1] == "Rewards from actions"
    assert rows["Reinforcement"][2] == "Maximise long-term reward"


def test_confusion_matrix_uses_manual_fix(tables):
    """Table 5.3.1 comes from data/manual/tables_fix.json."""
    t = tables["5.3.1"]
    assert t["source"] == "manual"
    assert t["rows"][0] == ["Actual Positive", "True positive (TP)", "False negative (FN)"]


def test_table_text_is_not_stored_twice(extracted):
    """Each table is ONE block of kind 'table'; its cells are not left as loose text."""
    blocks = extracted[0]
    table_blocks = [b for b in blocks if b["kind"] == "table"]
    assert len(table_blocks) == 15
    loose = [b for b in blocks if b["page"] == 47 and b["text"].startswith("medium yes slow")]
    assert loose == []
    guide = next(b for b in table_blocks if b["label"] == "Table A.1.1")
    assert guide["page"] == 47 and "| Kernel SVM | low | yes | slow |" in guide["text"]


def test_join_wrapped_rules():
    """Unit test for the cell-joining rules."""
    assert extract.join_wrapped("Linear / logistic re-", "gression") == "Linear / logistic regression"
    assert extract.join_wrapped("Maximise long-", "term reward") == "Maximise long-term reward"
    assert extract.join_wrapped("expectation–", "maximisation") == "expectation–maximisation"
    assert extract.join_wrapped("Inputs with correct", "labels") == "Inputs with correct labels"


# ---------------------------------------------------------------------------
# P3: figures
# ---------------------------------------------------------------------------

EXPECTED_FIGURE_PAGES = {
    "1.5.1": 8, "2.2.1": 12, "2.3.1": 13, "3.2.1": 16, "3.3.1": 17, "3.4.1": 18,
    "4.1.1": 21, "5.2.1": 25, "5.3.1": 27, "5.5.1": 27, "6.1.1": 29, "7.1.1": 33,
    "7.1.2": 34, "7.3.1": 36, "8.1.1": 39, "8.2.1": 39, "9.1.1": 43, "9.3.1": 45,
}


def test_eighteen_figures_on_the_right_pages(figures):
    """All 18 figures are found, each on its PDF page."""
    assert {n: f["page"] for n, f in figures.items()} == EXPECTED_FIGURE_PAGES


def test_figures_pass_validation(extracted):
    """Every figure has text inside it and a section."""
    assert extract.validate_figures(extracted[2]) == []


def test_figure_section_comes_from_label(figures):
    """Figure 3.4.1 floats to page 18 (after the 3.5 heading) but belongs to 3.4."""
    assert figures["3.4.1"]["page"] == 18
    assert figures["3.4.1"]["section"] == "3.4 The Bias–Variance Trade-off"


def test_loan_tree_labels_are_inside_the_figure(figures):
    """The words of the loan tree are read from inside the figure box."""
    text = figures["7.1.1"]["embedded_text"]
    for word in ["Income above 40k?", "Has guarantor?", "Debt ratio above 0.45?", "Approve", "Reject"]:
        assert word in text


def test_combining_hat_is_fixed(figures):
    """'̂y' (accent before the letter) is cleaned to 'ŷ' in Figure 3.2.1."""
    assert "ŷ = 1.91x + 3.43" in figures["3.2.1"]["embedded_text"]


def test_loose_figure_labels_are_removed(extracted):
    """Each figure is ONE block; its node labels are not left as loose text blocks."""
    blocks = extracted[0]
    figure_blocks = [b for b in blocks if b["kind"] == "figure"]
    assert len(figure_blocks) == 18
    loose = [b for b in blocks if b["kind"] == "text" and b["text"] == "Has guarantor?"]
    assert loose == []
    tree = next(b for b in figure_blocks if b["label"] == "Figure 7.1.1")
    assert tree["page"] == 33 and tree["section"] == "7.1 Decision Trees"


def test_checked_descriptions_are_loaded(figures):
    """The hand-checked descriptions for the key figures are used."""
    assert "debt ratio above 0.45 = yes THEN Reject" in figures["7.1.1"]["description"]
    assert "epoch 76" in figures["5.5.1"]["description"]
    assert "46 parameters" in figures["8.1.1"]["description"]


def test_figure_pngs_exist(figures):
    """Every figure has a rendered PNG (run scripts/extract_all.py first)."""
    from app import config
    missing = [f["png"] for f in figures.values() if not (config.ROOT_DIR / f["png"]).exists()]
    assert missing == []
