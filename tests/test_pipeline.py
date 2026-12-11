"""Pipeline tests with a FAKE LLM and a FAKE search (no API key, no index, no internet).

They check the rules that must hold whatever the LLM says: sources come from metadata,
maths comes from Python, weak search or "not in book" gives an empty source list.
"""

import json

import pytest

from app import config, pipeline
from app.llm import LLMError


@pytest.fixture(scope="module")
def chunks() -> dict[str, dict]:
    """Real chunks from chunks.json, by title or label."""
    data = json.loads(config.CHUNKS_JSON.read_text(encoding="utf-8"))
    return {(c["label"] or c["title"] or c["id"]): c for c in data}


def fake_search(results: list[dict], similarity: float = 0.6, label_matched: bool = False):
    """A search function that always returns the given chunks."""
    def search(_index, _question):
        return {"results": [{"chunk": c, "rrf": 0.1, "vector_similarity": similarity, "bm25": 1.0,
                             "forced": False} for c in results],
                "best_similarity": similarity, "label_matched": label_matched}
    return search


def fake_llm(plan: dict, answer: dict):
    """An LLM that returns `plan` for the first call and `answer` for the second."""
    replies = [plan, answer]
    def llm(_system, _user):
        return replies.pop(0), {"input_tokens": 100, "output_tokens": 20}
    return llm


def test_empty_question_is_rejected():
    """Whitespace-only questions raise QuestionError (API: 400)."""
    with pytest.raises(pipeline.QuestionError):
        pipeline.answer_question("   ", {}, llm=None, search=None)


def test_too_long_question_is_rejected():
    """Questions over the limit raise QuestionError."""
    with pytest.raises(pipeline.QuestionError):
        pipeline.answer_question("x" * (config.MAX_QUESTION_CHARS + 1), {}, llm=None, search=None)


def test_table_answer_gets_sources_from_metadata(chunks):
    """The source page/section/label come from the chunk, not from the LLM text."""
    table = chunks["Table A.1.1"]
    llm = fake_llm({"in_book": True, "false_premise": False, "needs_calculation": False},
                   {"answer": "k-nearest neighbours and kernel SVM (page 99!)", "used_chunks": [1]})
    out = pipeline.answer_question("Which algorithms are slow?", {}, llm=llm, search=fake_search([table]))
    assert out["sources"] == [{"section": "A.1 Algorithm Selection Guide", "page": 47,
                               "type": "table", "label": "Table A.1.1"}]
    assert out["assets"][0]["type"] == "table"


def test_calculation_is_done_in_python(chunks):
    """The plan names house_price; Python computes 179.5 and the working is always shown."""
    example = chunks["Worked Example: Reading a fitted model"]
    llm = fake_llm({"in_book": True, "needs_calculation": True,
                    "calculation": {"function": "house_price", "args": {"area": 70, "age": 5}}},
                   {"answer": "The predicted price is about $179,500.", "used_chunks": [1]})
    out = pipeline.answer_question("House-price model: 70 m², 5 years?", {}, llm=llm,
                                   search=fake_search([example]))
    assert "40 + 2.1 × 70 − 1.5 × 5" in out["answer"]       # working added by Python
    assert "$179,500" in out["working"]
    assert out["sources"][0]["page"] == 16


def test_plan_alone_cannot_refuse(chunks):
    """Eval T4/T5: the plan saw a shortened excerpt and said 'not in book'; the answer call decides."""
    llm = fake_llm({"in_book": False}, {"answer": "Dropout switches off random units in training.",
                                        "used_chunks": [1]})
    out = pipeline.answer_question("What does dropout do?", {}, llm=llm,
                                   search=fake_search([chunks["Table A.1.1"]]))
    assert out["answer"].startswith("Dropout") and out["sources"]


def test_answer_call_refusal_gives_empty_sources(chunks):
    """Not in the book: the answer call refuses -> fixed text and sources []."""
    llm = fake_llm({"in_book": False}, {"answer": "I don't know. The book does not cover this.",
                                        "used_chunks": []})
    out = pipeline.answer_question("What is the capital of France?", {}, llm=llm,
                                   search=fake_search([chunks["Table A.1.1"]]))
    assert out["answer"] == pipeline.NOT_IN_BOOK and out["sources"] == []


def test_weak_search_gives_empty_sources_even_if_plan_says_in_book(chunks):
    """Safety net: low similarity and no label match -> refuse, whatever the LLM thinks."""
    llm = fake_llm({"in_book": True}, {"answer": "Something", "used_chunks": [1]})
    out = pipeline.answer_question("Something far away", {}, llm=llm,
                                   search=fake_search([chunks["Table A.1.1"]], similarity=0.05))
    assert out["answer"] == pipeline.NOT_IN_BOOK and out["sources"] == []


def test_label_match_overrides_low_similarity(chunks):
    """A question that names Table 3.5.1 is never refused just because similarity is low."""
    llm = fake_llm({"in_book": True}, {"answer": "Only lasso sets weights to zero.", "used_chunks": [1]})
    out = pipeline.answer_question("Table 3.5.1?", {}, llm=llm,
                                   search=fake_search([chunks["Table 3.5.1"]], similarity=0.05,
                                                      label_matched=True))
    assert out["sources"][0]["label"] == "Table 3.5.1"


def test_answer_model_says_i_dont_know(chunks):
    """If the answer call refuses, sources are empty."""
    llm = fake_llm({"in_book": True}, {"answer": "I don't know. The book does not cover this.",
                                        "used_chunks": [1]})
    out = pipeline.answer_question("Adam learning rate?", {}, llm=llm,
                                   search=fake_search([chunks["Table 2.3.1"]]))
    assert out["sources"] == []


def test_bad_calculation_is_refused_safely(chunks):
    """Unknown function from the LLM -> safe message, no crash, no sources."""
    llm = fake_llm({"in_book": True, "needs_calculation": True,
                    "calculation": {"function": "launch_rockets", "args": {}}}, {})
    out = pipeline.answer_question("Compute it", {}, llm=llm,
                                   search=fake_search([chunks["Table A.1.1"]]))
    assert out["answer"] == pipeline.CANNOT_CALCULATE and out["sources"] == []


def test_invalid_used_chunks_fall_back_to_best_chunk(chunks):
    """Excerpt numbers that do not exist are ignored; the top chunk is used instead."""
    llm = fake_llm({"in_book": True}, {"answer": "Reject.", "used_chunks": [99, "x"]})
    out = pipeline.answer_question("Loan tree?", {}, llm=llm,
                                   search=fake_search([chunks["Figure 7.1.1"]]))
    assert out["sources"] == [{"section": "7.1 Decision Trees", "page": 33,
                               "type": "figure", "label": "Figure 7.1.1"}]
    assert out["assets"][0]["url"] == "/figures/fig_7_1_1.png"


def test_llm_error_is_passed_on(chunks):
    """If the LLM is down, LLMError goes up to the API (which returns 503)."""
    def broken_llm(_system, _user):
        raise LLMError("timeout")
    with pytest.raises(LLMError):
        pipeline.answer_question("Anything", {}, llm=broken_llm,
                                 search=fake_search([chunks["Table A.1.1"]]))


def test_parse_json_handles_extra_text():
    """The LLM wrapper can read JSON even with text around it."""
    from app.llm import parse_json
    assert parse_json('Sure! {"answer": "x", "used_chunks": [1]} Bye') == {"answer": "x", "used_chunks": [1]}
    with pytest.raises(LLMError):
        parse_json("no json here")


def test_rate_limit_wait_reads_groq_message():
    """A 429 'try again in 2.625s' -> wait about 3 s; other errors -> None."""
    from app.llm import rate_limit_wait
    error = Exception("Error code: 429 - Rate limit reached ... Please try again in 2.625s. Need more")
    assert rate_limit_wait(error) == pytest.approx(3.125)
    assert rate_limit_wait(Exception("429 ... try again in 1m3.5s")) == 30.0      # capped
    assert rate_limit_wait(Exception("Error code: 401 - invalid api key")) is None


def test_plan_excerpts_shorten_text_but_keep_figures_whole(chunks):
    """Normal text is cut for the plan call; figures/tables stay whole (the loan-tree bug)."""
    from app.pipeline import format_chunks
    text_chunk = next(c for c in chunks.values() if c["kind"] == "text" and c["words"] > 150)
    tree = chunks["Figure 7.1.1"]
    cut = format_chunks([{"chunk": text_chunk}], max_words=40)
    assert cut.endswith("...") and len(cut.split(" ")) < len(format_chunks([{"chunk": text_chunk}]).split(" "))
    whole = format_chunks([{"chunk": tree}], max_words=40)
    assert "debt ratio above 0.45 = yes THEN Reject" in whole


def test_label_match_is_not_refused_by_the_plan_alone_v1(chunks):
    """Question names the figure: plan says 'not in book', but the answer call still runs."""
    llm = fake_llm({"in_book": False}, {"answer": "Reject.", "used_chunks": [1]})
    out = pipeline.answer_question("Loan tree: income above 40k, debt ratio 0.5?", {}, llm=llm,
                                   search=fake_search([chunks["Figure 7.1.1"]], label_matched=True))
    assert out["answer"] == "Reject." and out["sources"][0]["label"] == "Figure 7.1.1"


def test_calculation_adds_its_book_source_first(chunks):
    """Eval C2: the LLM cited the fraud example; the medical-test source must come from the calculator."""
    llm = fake_llm({"in_book": True, "needs_calculation": True,
                    "calculation": {"function": "bayes_test",
                                    "args": {"prevalence": 10, "sensitivity": 95, "false_positive_rate": 5}}},
                   {"answer": "About 67.9%.", "used_chunks": [1]})
    index_with_chunks = {"chunks": list(chunks.values())}
    out = pipeline.answer_question("Medical test, 10% ill?", index_with_chunks, llm=llm,
                                   search=fake_search([chunks["Worked Example: Why accuracy can mislead"]]))
    assert out["sources"][0]["page"] == 11                       # medical test, first
    assert any(s["page"] == 26 for s in out["sources"])          # the LLM's pick is kept after it


def test_every_calc_source_title_exists(chunks):
    """Each title in CALC_SOURCE_TITLES is a real chunk title or label."""
    titles = {c["title"] for c in chunks.values()} | {c["label"] for c in chunks.values()}
    assert set(pipeline.CALC_SOURCE_TITLES.values()) <= titles


def test_unknown_name_is_refused_without_llm():
    """Eval N2: 'How does the BERT model work?' found attention chunks and the LLM answered from
    its own knowledge. BERT is not in the book, so we refuse before any LLM call."""
    data = json.loads(config.CHUNKS_JSON.read_text(encoding="utf-8"))
    search_index = {"by_id": {c["id"]: c for c in data}}
    out = pipeline.answer_question("How does the BERT model work?", search_index, llm=None, search=None)
    assert out["answer"] == pipeline.NOT_IN_BOOK
    assert out["sources"] == []


def test_known_names_are_not_refused():
    """Names the book uses (also as KNN, SVMs, t-SNE) must never trigger the name check."""
    data = json.loads(config.CHUNKS_JSON.read_text(encoding="utf-8"))
    search_index = {"by_id": {c["id"]: c for c in data}}
    for question in ["What is KNN?", "Compare SVMs and CNNs", "What does ROC AUC show?",
                     "Is PCA the same as SVD?", "Explain t-SNE", "WHAT IS OVERFITTING?"]:
        assert pipeline.unknown_names(question, search_index) == [], question
    assert pipeline.unknown_names("Explain LSTM networks", search_index) == ["LSTM"]
