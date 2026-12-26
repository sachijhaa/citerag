"""Pydantic v2 API schemas for CiteRAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank", "agent"]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600, description="User question to answer from the corpus")
    mode: RetrievalMode = Field(default="agent", description="Retrieval/orchestration mode")
    doc_ids: list[str] | None = Field(default=None, description="Optional filter by document IDs")
    version: str | None = Field(default=None, description="Optional filter by document version (e.g. v2.0)")


class FeedbackRequest(BaseModel):
    answer_id: str = Field(..., min_length=3, max_length=64)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=500)
