"""Request and response models for the API (the exact contract from the task)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """POST /ask body: {"question": "your question here"}."""

    model_config = ConfigDict(extra="forbid")  # unknown fields -> 422

    question: str = Field(..., description="A question about Machine_Learning_Essentials.pdf")


class Source(BaseModel):
    """Where the answer comes from. page = PDF page (1-48), NOT the printed page number."""

    section: str = Field(..., examples=["7.1 Decision Trees"])
    page: int = Field(..., ge=1, le=48, examples=[33])
    type: Literal["text", "table", "figure", "formula"]
    label: str = Field("", examples=["Figure 7.1.1"])


class AskResponse(BaseModel):
    """POST /ask answer. If the book has no answer, sources is an empty list."""

    answer: str
    sources: list[Source]


class HealthResponse(BaseModel):
    """GET /health: is the service ready to answer?"""

    status: str
    index_ready: bool
    chunks: int
    llm_provider: str
    llm_model: str
    llm_key_set: bool
    detail: str = ""
