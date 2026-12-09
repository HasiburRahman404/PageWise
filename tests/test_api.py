"""API tests with a FAKE pipeline and index (no API key, no Chroma, no internet needed)."""

import pytest
from fastapi.testclient import TestClient

from app import main, pipeline
from app.llm import LLMError

GOOD_ANSWER = {
    "answer": "Reject.",
    "sources": [{"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}],
    "working": "", "assets": [], "latency_ms": 5, "usage": {}, "debug": {"plan": {}},
}


@pytest.fixture
def client(monkeypatch):
    """A test client with a fake index; each test sets its own fake answer_question."""
    monkeypatch.setattr(main, "get_search_index", lambda: {"chunks": []})
    return TestClient(main.app, raise_server_exceptions=False)  # no `with`: skip start-up loading


def use_pipeline(monkeypatch, fake) -> None:
    """Replace the real pipeline with `fake(question, index)`."""
    monkeypatch.setattr(pipeline, "answer_question", fake)


def test_ask_returns_exact_contract(client, monkeypatch):
    """Only `answer` and `sources` are returned, with the four source fields."""
    use_pipeline(monkeypatch, lambda q, idx: GOOD_ANSWER)
    response = client.post("/ask", json={"question": "Loan tree: income above 40k, debt ratio 0.5?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Reject.", "sources": GOOD_ANSWER["sources"]}


def test_not_in_book_has_empty_sources(client, monkeypatch):
    """'I don't know' answers come back with sources = []."""
    use_pipeline(monkeypatch, lambda q, idx: {**GOOD_ANSWER, "answer": pipeline.NOT_IN_BOOK, "sources": []})
    response = client.post("/ask", json={"question": "What is the capital of France?"})
    assert response.status_code == 200 and response.json()["sources"] == []


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_empty_question_gives_400(client, question):
    """Empty or whitespace question -> 400 with a clear message (real validation, no LLM call)."""
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 400
    assert response.json() == {"detail": "Question must not be empty."}


def test_too_long_question_gives_400(client):
    """Over 1000 characters -> 400."""
    response = client.post("/ask", json={"question": "why " * 300})
    assert response.status_code == 400 and "too long" in response.json()["detail"]


@pytest.mark.parametrize("body", [
    {},                                   # missing field
    {"query": "wrong field name"},        # wrong field
    {"question": 42},                     # not a string
    {"question": "ok", "extra": 1},       # unknown extra field
])
def test_wrong_body_gives_422(client, body):
    """Wrong JSON body -> 422 from Pydantic."""
    assert client.post("/ask", json=body).status_code == 422


def test_not_json_gives_422(client):
    """Body that is not JSON at all -> 422."""
    response = client.post("/ask", content="question=hello", headers={"Content-Type": "text/plain"})
    assert response.status_code == 422


def test_llm_error_gives_503(client, monkeypatch):
    """LLM down (timeout, 429 after retries, bad key) -> 503 with a friendly message."""
    def broken(q, idx):
        raise LLMError("timeout")
    use_pipeline(monkeypatch, broken)
    response = client.post("/ask", json={"question": "What is dropout?"})
    assert response.status_code == 503
    assert response.json() == {"detail": main.LLM_NOT_AVAILABLE}


def test_empty_question_gives_400_even_without_index(monkeypatch):
    """Bad input is checked BEFORE the index, so it is always 400 (not 503)."""
    monkeypatch.setattr(main, "load_search_index", lambda: main.STATE.update(index=None))
    main.STATE.update(index=None)
    response = TestClient(main.app).post("/ask", json={"question": "  "})
    assert response.status_code == 400


def test_index_missing_gives_503(monkeypatch):
    """No index built -> 503 telling the user to run build_index.py."""
    def no_index() -> None:
        main.STATE.update(index=None, error="missing")
    monkeypatch.setattr(main, "load_search_index", no_index)
    main.STATE.update(index=None)
    client = TestClient(main.app, raise_server_exceptions=False)
    response = client.post("/ask", json={"question": "What is dropout?"})
    assert response.status_code == 503
    assert response.json() == {"detail": main.INDEX_NOT_READY}


def test_unexpected_error_gives_safe_500(client, monkeypatch):
    """A bug inside -> 500 with a safe message; no stack trace or error text leaks out."""
    def crash(q, idx):
        raise KeyError("secret internal detail")
    use_pipeline(monkeypatch, crash)
    response = client.post("/ask", json={"question": "What is dropout?"})
    assert response.status_code == 500
    assert response.json() == {"detail": main.SERVER_ERROR}
    assert "secret" not in response.text


def test_health_reports_state(monkeypatch):
    """/health never fails; it says whether the index and the LLM key are ready."""
    monkeypatch.setattr(main, "load_search_index", lambda: None)
    main.STATE.update(index={"chunks": [1, 2, 3]}, error="")
    data = TestClient(main.app).get("/health").json()
    assert data["index_ready"] is True and data["chunks"] == 3
    main.STATE.update(index=None, error="missing")
    data = TestClient(main.app).get("/health").json()
    assert data["index_ready"] is False and data["status"] == "degraded"


def test_bad_page_from_pipeline_is_caught(client, monkeypatch):
    """If a source ever had a page outside 1-48, the response model refuses it (500, not bad data)."""
    bad = {**GOOD_ANSWER, "sources": [{"section": "x", "page": 99, "type": "text", "label": ""}]}
    use_pipeline(monkeypatch, lambda q, idx: bad)
    assert client.post("/ask", json={"question": "anything"}).status_code == 500


def test_api_chat_returns_extra_fields(client, monkeypatch):
    """/api/chat (web page) = /ask fields + working, assets, latency_ms, usage."""
    use_pipeline(monkeypatch, lambda q, idx: {**GOOD_ANSWER, "working": "2 − 0.4 = 1.6",
                                              "assets": [{"type": "figure", "url": "/figures/fig_7_1_1.png"}]})
    data = client.post("/api/chat", json={"question": "Loan tree?"}).json()
    assert data["answer"] == "Reject." and data["working"] == "2 − 0.4 = 1.6"
    assert data["assets"][0]["url"] == "/figures/fig_7_1_1.png" and "latency_ms" in data


def test_api_chat_has_the_same_errors(client):
    """/api/chat checks input the same way as /ask."""
    assert client.post("/api/chat", json={"question": " "}).status_code == 400


def test_web_page_is_served():
    """GET / returns the HTML page; its CSS and JS are served from /static."""
    client = TestClient(main.app)
    page = client.get("/")
    assert page.status_code == 200 and "PageWise" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_outline_lists_chapters_and_sections(monkeypatch):
    """/api/outline gives the contents for the web page: 10 chapters, 41 sections, first PDF pages."""
    import json
    from app import config
    chunks = json.loads(config.CHUNKS_JSON.read_text(encoding="utf-8"))
    monkeypatch.setattr(main, "get_search_index", lambda: {"chunks": chunks})
    chapters = TestClient(main.app).get("/api/outline").json()["chapters"]
    assert [c["number"] for c in chapters] == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "A"]
    assert sum(len(c["sections"]) for c in chapters) == 41
    sections = {s["number"]: s["page"] for c in chapters for s in c["sections"]}
    assert sections["7.1"] == 33 and sections["6.2"] == 30 and sections["A.1"] == 47
