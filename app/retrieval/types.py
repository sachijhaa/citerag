"""Typed retrieval data models shared across ingestion, indexing, and agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    heading_path: str
    text: str
    embedded_text: str
    page: int = 1
    source_url: str = ""
    version: str = "v1.0"
    date: str = ""
    doc_format: str = "md"
    chunk_type: str = "prose"  # prose | table
    token_count: int = 0
    content_hash: str = ""
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(**data)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str  # dense | bm25 | rrf | rerank
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None

    def to_source_dict(self, citation_index: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.chunk.id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "heading_path": self.chunk.heading_path,
            "text": self.chunk.text,
            "page": self.chunk.page,
            "source_url": self.chunk.source_url,
            "version": self.chunk.version,
            "date": self.chunk.date,
            "doc_format": self.chunk.doc_format,
            "chunk_type": self.chunk.chunk_type,
            "score": round(self.score, 4),
            "source": self.source,
            "dense_score": round(self.dense_score, 4) if self.dense_score is not None else None,
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else None,
            "rrf_score": round(self.rrf_score, 4) if self.rrf_score is not None else None,
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "prev_chunk_id": self.chunk.prev_chunk_id,
            "next_chunk_id": self.chunk.next_chunk_id,
        }
        if citation_index is not None:
            payload["citation_index"] = citation_index
        return payload


@dataclass
class DocumentMeta:
    doc_id: str
    title: str
    filename: str
    doc_format: str
    version: str
    date: str
    source_url: str
    chunk_count: int = 0
    table_count: int = 0
    content_hash: str = ""
    headings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
