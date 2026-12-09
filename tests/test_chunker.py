"""Checks the chunk rules (no embedding model needed)."""

import json

import pytest

from app import chunker, config, index


@pytest.fixture(scope="module")
def chunks() -> list[dict]:
    """Make chunks from the saved blocks.json (run scripts/extract_all.py first)."""
    blocks = json.loads(config.BLOCKS_JSON.read_text(encoding="utf-8"))
    return chunker.make_chunks(blocks)


def test_tables_and_figures_are_single_chunks(chunks):
    """15 table chunks and 18 figure chunks, each with its label and the right type."""
    tables = [c for c in chunks if c["kind"] == "table"]
    figures = [c for c in chunks if c["kind"] == "figure"]
    assert len(tables) == 15 and all(c["type"] == "table" and c["label"].startswith("Table ") for c in tables)
    assert len(figures) == 18 and all(c["type"] == "figure" and c["label"].startswith("Figure ") for c in figures)


def test_formula_chunks_use_clean_formulas(chunks):
    """The 4 numbered equations are formula chunks with the hand-checked text."""
    formulas = {c["equation"]: c for c in chunks if c["kind"] == "formula"}
    assert set(formulas) == {"2.2.1", "2.3.1", "3.1.1", "4.1.1"}
    assert "sigmoid(z) = 1 / (1 + e^(−z))" in formulas["4.1.1"]["text"]
    assert "Definition 2.2.1" in formulas["2.2.1"]["text"]          # stays with its definition
    assert all(c["type"] == "formula" and c["label"] == "" for c in formulas.values())


def test_worked_example_is_not_split(chunks):
    """The house-price worked example (title + body) is one chunk on PDF page 16."""
    chunk = next(c for c in chunks if c["title"] == "Worked Example: Reading a fitted model")
    assert "40 + 210 − 30 = 220" in chunk["text"]
    assert chunk["page"] == 16 and chunk["section"] == "3.2 Fitting by Least Squares"


def test_chunk_sizes(chunks):
    """No chunk is longer than the hard maximum."""
    assert max(c["words"] for c in chunks) <= chunker.HARD_MAX_WORDS


def test_every_chunk_has_header_section_and_pdf_page(chunks):
    """Header line, a section, and a PDF page between 1 and 48."""
    for c in chunks:
        assert c["text"].startswith(f"[Section {c['section']} | PDF page")
        assert 1 <= c["page"] <= 48


def test_cover_and_contents_are_skipped(chunks):
    """The contents pages only hold page numbers, so they are not searchable."""
    assert not any(c["section"] in ("Cover", "Contents") for c in chunks)


def test_summaries_and_exercises(chunks):
    """9 chapter summaries and 9 exercise sets, each one chunk."""
    assert sum(c["kind"] == "summary" for c in chunks) == 9
    assert sum(c["kind"] == "exercises" for c in chunks) == 9


def test_tokenize():
    """BM25 tokens keep labels whole and strip simple plurals."""
    tokens = index.tokenize("Which algorithms are in Table 3.5.1? Scales")
    assert "3.5.1" in tokens and "algorithm" in tokens and "scale" in tokens
    assert "which" not in tokens


def test_label_shortcut(chunks):
    """Questions that name a table, figure, equation or a known example find that chunk."""
    fake_index = {"chunks": chunks}
    def titles(question: str) -> list[str]:
        by_id = {c["id"]: c for c in chunks}
        return [by_id[i]["title"] for i in index.label_matches(fake_index, question)]
    assert titles("What does table 3.5.1 say?") == ["Table 3.5.1"]
    assert titles("Loan tree: income above 40k. Approve?") == ["Figure 7.1.1"]
    assert titles("Use the house-price model") == ["Worked Example: Reading a fitted model"]
    assert titles("Explain equation (2.3.1)") == ["Equation (2.3.1)"]
    assert titles("What is the capital of France?") == []


def test_chapter_and_section_shortcut(chunks):
    """'chapter 1' -> intro + Chapter Summary; 'section 3.5' -> that section's text (web page contents)."""
    fake_index = {"chunks": chunks}
    by_id = {c["id"]: c for c in chunks}
    chapter = [by_id[i] for i in index.label_matches(fake_index, "What does chapter 1 cover?")]
    assert {c["kind"] for c in chapter} == {"text", "summary"} and all(c["chapter"].startswith("1 ") for c in chapter)
    assert index.label_matches(fake_index, "Summarise chapter A")             # appendix fallback
    section = [by_id[i] for i in index.label_matches(fake_index, "Explain section 3.5 Regularisation")]
    assert section and all(c["section"] == "3.5 Regularisation" for c in section)
    assert index.label_matches(fake_index, "Is Table 3.5.1 in section 3.5?")  # label + section both work


def test_book_outline(chunks):
    """10 chapters (1-9 + A) with their sections and first PDF pages."""
    outline = index.book_outline(chunks)
    assert [c["number"] for c in outline] == [str(n) for n in range(1, 10)] + ["A"]
    assert outline[6]["sections"][0] == {"number": "7.1", "title": "Decision Trees", "page": 33}


def test_rrf_merge():
    """A chunk ranked high in both lists beats chunks found by only one."""
    scores = index.rrf_merge([["a", "b", "c"], ["b", "d"]])
    assert max(scores, key=scores.get) == "b"


@pytest.mark.parametrize("start_text, page", [
    ("Definition 8.4.1 (Dropout)", 41),                # eval T4: was reported as p40
    ("Definition 6.1.2 (Curse of dimensionality)", 30), # eval T5: was inside a p29 chunk
    ("Definition 6.2.2 (Laplace smoothing)", 31),       # chunk spans p30-31; most words on p31
])
def test_chunk_pages_are_exact(chunks, start_text, page):
    """A chunk's page is where its text really is (new page = new chunk; 2-page chunk = main page)."""
    chunk = next(c for c in chunks if start_text in c["text"])
    assert chunk["page"] == page


def test_text_chunks_only_span_pages_for_cut_paragraphs(chunks):
    """A text chunk may cover 2 pages only when a paragraph is cut by the page break."""
    for c in chunks:
        if c["kind"] == "text":
            assert len(c["pages"]) <= 2


def test_chapter_questions_find_intro_and_summary(chunks):
    """UI bug: 'What does chapter 1 cover?' said 'not in the book'. Now it gets chapter 1's intro + summary."""
    fake_index = {"chunks": chunks}
    by_id = {c["id"]: c for c in chunks}
    picked = [by_id[i] for i in index.label_matches(fake_index, "What does chapter 1 cover?")]
    assert {c["kind"] for c in picked} == {"text", "summary"}
    assert all(c["chapter"].startswith("1 ") for c in picked)
    summary = next(c for c in picked if c["kind"] == "summary")
    assert "Chapter Summary (1 What Is Machine Learning?)" in summary["text"]
    appendix = [by_id[i] for i in index.label_matches(fake_index, "Summarize the appendix")]
    assert appendix and all(c["chapter"].startswith("A ") for c in appendix)
    assert index.label_matches(fake_index, "What is a chapter?") == []


def test_section_question_finds_that_section(chunks):
    """'Explain section 3.5' (web page contents) -> text chunks of section 3.5 only."""
    by_id = {c["id"]: c for c in chunks}
    picked = [by_id[i] for i in index.label_matches({"chunks": chunks}, "Explain section 3.5 Regularisation.")]
    assert picked and all(c["section"].startswith("3.5 ") for c in picked)
