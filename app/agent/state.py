"""Typed agent state matching the LangGraph pipeline specification."""

from __future__ import annotations

from typing import Any, TypedDict

from app.retrieval.types import ScoredChunk


class AgentState(TypedDict, total=False):
    question: str
    mode: str
    doc_ids: list[str] | None
    version: str | None

    # Routing & query planning
    route: str  # answerable | decline
    route_reason: str
    rewritten_queries: list[str]
    is_multi_part: bool

    # Retrieval & grading
    attempts: int
    candidates: list[ScoredChunk]
    evidence: list[ScoredChunk]
    top_evidence_score: float
    retrieval_trace: dict[str, Any]
    grade_decision: str  # generate | rewrite | abstain
    grade_reason: str

    # Generation & verification
    draft_answer: str
    final_answer: str
    cited_indices: list[int]
    verification_results: list[dict[str, Any]]
    citation_precision: float
    abstained: bool
    error_code: str | None

    # Observability
    trace: list[dict[str, Any]]
    model_calls: int
    total_tokens: int
