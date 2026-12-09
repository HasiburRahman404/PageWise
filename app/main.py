"""FastAPI app. Run:  python -m uvicorn app.main:app --reload   then open http://127.0.0.1:8000/docs

Endpoints:
    POST /ask       {"question": "..."} -> {"answer": "...", "sources": [...]}   (the task contract)
    POST /api/chat  same + working, assets, latency_ms, usage                   (used by the web page)
    GET  /api/outline  chapters -> sections -> PDF page                         (web page contents)
    GET  /health    is the index loaded, is an LLM key set?
    GET  /          the web page;  GET /figures/fig_7_1_1.png  figure images
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config, index, pipeline
from app.llm import LLMError
from app.schemas import AskRequest, AskResponse, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pagewise.api")

INDEX_NOT_READY = "The book index is not ready. Run scripts/build_index.py."
LLM_NOT_AVAILABLE = "The language model is not available right now. Please try again."
SERVER_ERROR = "Something went wrong on the server. Please try again."

# The loaded search index lives here (filled at start-up, or on the first request).
STATE: dict = {"index": None, "error": ""}


def load_search_index() -> None:
    """Try to load the index. Never crash: remember the error for /health and /ask."""
    try:
        STATE["index"] = index.load_index()
        STATE["error"] = ""
        log.info("Index loaded: %d chunks", len(STATE["index"]["chunks"]))
    except Exception as error:  # missing index, missing chunks.json, broken DB ...
        STATE["index"] = None
        STATE["error"] = str(error)
        log.warning("Index not ready: %s", error)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the index once when the server starts."""
    load_search_index()
    if not config.has_llm_key():
        log.warning("No LLM key for provider %s; /ask will return 503", config.LLM_PROVIDER)
    yield


app = FastAPI(
    title="PageWise",
    description="Answers questions ONLY from Machine_Learning_Essentials.pdf, with section, PDF page "
                "and table/figure sources.",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR = config.ROOT_DIR / "app" / "static"
if config.FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=config.FIGURES_DIR), name="figures")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_search_index() -> dict:
    """The loaded index, or HTTP 503 if it is not ready."""
    if STATE["index"] is None:
        load_search_index()  # maybe it was built after the server started
    if STATE["index"] is None:
        raise HTTPException(status_code=503, detail=INDEX_NOT_READY)
    return STATE["index"]


@app.exception_handler(Exception)
async def unexpected_error(_request: Request, error: Exception) -> JSONResponse:
    """Any other error: full log on the server, a safe message for the user (no stack trace)."""
    log.exception("Unexpected error: %s", error)
    return JSONResponse(status_code=500, content={"detail": SERVER_ERROR})


def run_pipeline(raw_question: str) -> dict:
    """Shared by /ask and /api/chat: check input (400), index (503), then answer (503 if LLM down)."""
    try:
        question = pipeline.validate_question(raw_question)    # bad input -> 400 first
    except pipeline.QuestionError as error:
        raise HTTPException(status_code=400, detail=str(error))
    search_index = get_search_index()                          # no index -> 503
    try:
        return pipeline.answer_question(question, search_index)
    except pipeline.QuestionError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except LLMError as error:
        log.error("LLM error: %s", error)
        raise HTTPException(status_code=503, detail=LLM_NOT_AVAILABLE)


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    """Answer a question from the book. Returns only `answer` and `sources` (the task contract)."""
    result = run_pipeline(body.question)
    return AskResponse(answer=result["answer"], sources=result["sources"])


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: AskRequest) -> ChatResponse:
    """Same answer as /ask, plus the calculation working, figure/table assets, speed and tokens."""
    result = run_pipeline(body.question)
    return ChatResponse(answer=result["answer"], sources=result["sources"], working=result["working"],
                        assets=result["assets"], latency_ms=result["latency_ms"], usage=result["usage"])


@app.get("/api/outline")
def outline() -> dict:
    """The book's contents (chapters and sections with their first PDF page), from the index."""
    return {"chapters": index.book_outline(get_search_index()["chunks"])}


@app.get("/", include_in_schema=False)
def web_page() -> FileResponse:
    """The chat web page (bonus)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Service status. Never fails: it reports problems instead."""
    if STATE["index"] is None:
        load_search_index()
    ready = STATE["index"] is not None
    model = config.GEMINI_MODEL if config.LLM_PROVIDER == "gemini" else config.GROQ_MODEL
    return HealthResponse(
        status="ok" if ready and config.has_llm_key() else "degraded",
        index_ready=ready,
        chunks=len(STATE["index"]["chunks"]) if ready else 0,
        llm_provider=config.LLM_PROVIDER,
        llm_model=model,
        llm_key_set=config.has_llm_key(),
        detail="" if ready else (STATE["error"] or INDEX_NOT_READY),
    )
