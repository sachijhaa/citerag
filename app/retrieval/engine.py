"""Unified RetrievalEngine: loads indexes once at startup and serves all retrieval modes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedder import Embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker
from app.retrieval.types import Chunk, DocumentMeta, ScoredChunk
from app.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


class RetrievalEngine:
    """Thread-safe read-optimized retrieval engine supporting dense, bm25, hybrid, and rerank."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.processed_dir: Path = self.settings.processed_dir
        self.chunks: list[Chunk] = []
        self.chunk_map: dict[str, Chunk] = {}
        self.documents: list[DocumentMeta] = []

        self.embedder = Embedder(
            backend=self.settings.embedding_backend,
            model_name=self.settings.embedding_model,
        )
        self.bm25 = BM25Index()
        self.vector_store = VectorStore(
            qdrant_enabled=self.settings.qdrant_enabled,
            qdrant_url=self.settings.qdrant_url,
            qdrant_api_key=self.settings.qdrant_api_key,
            collection=self.settings.qdrant_collection,
        )
        self.reranker = Reranker(
            backend=self.settings.reranker_backend,
            model_name=self.settings.reranker_model,
        )
        self._loaded = False

    def load(self) -> None:
        chunks_path = self.processed_dir / "chunks.jsonl"
        docs_path = self.processed_dir / "documents.json"
        bm25_path = self.processed_dir / "bm25_index.json"

        if not chunks_path.exists():
            logger.warning("Index not found at %s; run scripts/build_index.py first", chunks_path)
            self._loaded = False
            return

        self.chunks = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.chunks.append(Chunk.from_dict(json.loads(line)))
        self.chunk_map = {c.id: c for c in self.chunks}

        if docs_path.exists():
            raw_docs = json.loads(docs_path.read_text(encoding="utf-8"))
            self.documents = [DocumentMeta(**d) for d in raw_docs]

        self.embedder.load_state(self.processed_dir)
        self.vector_store.load(self.processed_dir)
        if bm25_path.exists():
            self.bm25 = BM25Index.load(bm25_path)

        self._loaded = True
        logger.info(
            "Loaded %d chunks across %d documents (vector=%s, embedder=%s, reranker=%s)",
            len(self.chunks),
            len(self.documents),
            self.vector_store.active_backend,
            self.embedder.active_backend,
            self.reranker.active_backend,
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded and len(self.chunks) > 0

    def _matches_filters(
        self, chunk: Chunk, doc_ids: list[str] | None, version: str | None
    ) -> bool:
        if doc_ids and chunk.doc_id not in doc_ids:
            return False
        if version and chunk.version != version:
            return False
        return True

    def retrieve(
        self,
        queries: list[str],
        mode: str = "hybrid_rerank",
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        version: str | None = None,
    ) -> tuple[list[ScoredChunk], dict[str, Any]]:
        """Execute retrieval across one or more queries and return scored chunks + debug trace."""
        if not self.is_loaded:
            return [], {"error": "index_not_loaded"}

        final_k = top_k or self.settings.rerank_top_k
        dense_k = self.settings.dense_top_k
        bm25_k = self.settings.bm25_top_k
        rrf_k = self.settings.rrf_k

        dense_lists: list[list[tuple[str, float]]] = []
        bm25_lists: list[list[tuple[str, float]]] = []
        dense_best: dict[str, tuple[float, int]] = {}
        bm25_best: dict[str, tuple[float, int]] = {}

        if mode in {"dense", "hybrid", "hybrid_rerank", "agent"}:
            q_vecs = self.embedder.encode(queries)
            for qv in q_vecs:
                hits = self.vector_store.search(qv, top_k=dense_k, doc_ids=doc_ids, version=version)
                dense_lists.append(hits)
                for rank, (cid, score) in enumerate(hits, start=1):
                    prev = dense_best.get(cid)
                    if prev is None or score > prev[0]:
                        dense_best[cid] = (score, rank)

        if mode in {"bm25", "hybrid", "hybrid_rerank", "agent"}:
            for q in queries:
                hits = self.bm25.search(q, top_k=bm25_k)
                if doc_ids or version:
                    hits = [
                        (cid, s)
                        for cid, s in hits
                        if cid in self.chunk_map and self._matches_filters(self.chunk_map[cid], doc_ids, version)
                    ]
                bm25_lists.append(hits)
                for rank, (cid, score) in enumerate(hits, start=1):
                    prev = bm25_best.get(cid)
                    if prev is None or score > prev[0]:
                        bm25_best[cid] = (score, rank)

        trace_info: dict[str, Any] = {
            "mode": mode,
            "queries": queries,
            "dense_candidates": [
                {"id": cid, "score": round(sc, 4), "rank": rk, "title": self.chunk_map[cid].title}
                for cid, (sc, rk) in sorted(dense_best.items(), key=lambda x: -x[1][0])[:8]
                if cid in self.chunk_map
            ],
            "bm25_candidates": [
                {"id": cid, "score": round(sc, 4), "rank": rk, "title": self.chunk_map[cid].title}
                for cid, (sc, rk) in sorted(bm25_best.items(), key=lambda x: -x[1][0])[:8]
                if cid in self.chunk_map
            ],
        }

        if mode == "dense":
            ranked = sorted(dense_best.items(), key=lambda x: -x[1][0])[:final_k]
            results = [
                ScoredChunk(
                    chunk=self.chunk_map[cid],
                    score=sc,
                    source="dense",
                    dense_score=sc,
                    dense_rank=rk,
                )
                for cid, (sc, rk) in ranked
                if cid in self.chunk_map
            ]
            return results, trace_info

        if mode == "bm25":
            ranked = sorted(bm25_best.items(), key=lambda x: -x[1][0])[:final_k]
            results = [
                ScoredChunk(
                    chunk=self.chunk_map[cid],
                    score=sc,
                    source="bm25",
                    bm25_score=sc,
                    bm25_rank=rk,
                )
                for cid, (sc, rk) in ranked
                if cid in self.chunk_map
            ]
            return results, trace_info

        # Fuse all dense and bm25 ranked lists via RRF
        fused = reciprocal_rank_fusion(
            dense_lists + bm25_lists,
            k=rrf_k,
            top_n=self.settings.rerank_candidates,
        )
        candidates: list[ScoredChunk] = []
        for cid, rrf_score in fused:
            ch = self.chunk_map.get(cid)
            if ch is None:
                continue
            d_info = dense_best.get(cid)
            b_info = bm25_best.get(cid)
            candidates.append(
                ScoredChunk(
                    chunk=ch,
                    score=rrf_score,
                    source="rrf",
                    dense_score=d_info[0] if d_info else None,
                    dense_rank=d_info[1] if d_info else None,
                    bm25_score=b_info[0] if b_info else None,
                    bm25_rank=b_info[1] if b_info else None,
                    rrf_score=rrf_score,
                )
            )

        trace_info["fused_count"] = len(candidates)
        trace_info["before_rerank"] = [
            {
                "id": c.chunk.id,
                "title": c.chunk.title,
                "rrf_score": round(c.rrf_score or 0.0, 4),
                "dense_rank": c.dense_rank,
                "bm25_rank": c.bm25_rank,
            }
            for c in candidates[:8]
        ]

        if mode == "hybrid":
            return candidates[:final_k], trace_info

        # Cross-encoder / lightweight reranking
        rerank_query = " ".join(queries)
        reranked = self.reranker.rerank(rerank_query, candidates, top_k=final_k)
        trace_info["after_rerank"] = [
            {
                "id": c.chunk.id,
                "title": c.chunk.title,
                "rerank_score": round(c.rerank_score or 0.0, 4),
                "rrf_score": round(c.rrf_score or 0.0, 4),
                "dense_rank": c.dense_rank,
                "bm25_rank": c.bm25_rank,
            }
            for c in reranked
        ]
        return reranked, trace_info

    def get_chunk_with_neighbors(self, chunk_id: str) -> dict[str, Any] | None:
        ch = self.chunk_map.get(chunk_id)
        if ch is None:
            return None
        data = ch.to_dict()
        data["prev_chunk"] = (
            self.chunk_map[ch.prev_chunk_id].text[:240]
            if ch.prev_chunk_id and ch.prev_chunk_id in self.chunk_map
            else None
        )
        data["next_chunk"] = (
            self.chunk_map[ch.next_chunk_id].text[:240]
            if ch.next_chunk_id and ch.next_chunk_id in self.chunk_map
            else None
        )
        return data

    def build_3d_knowledge_graph(self) -> dict[str, Any]:
        """Return deterministic 3D orbital constellation coordinates for the frontend Three.js view."""
        if not self.is_loaded:
            return {"nodes": [], "edges": [], "documents": []}

        palette = [
            "#22d3ee",  # cyan
            "#a78bfa",  # violet
            "#34d399",  # emerald
            "#fbbf24",  # amber
            "#f472b6",  # pink
            "#60a5fa",  # blue
            "#fb923c",  # orange
        ]
        doc_colors: dict[str, str] = {}
        doc_centers: dict[str, tuple[float, float, float]] = {}
        n_docs = max(1, len(self.documents))

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        for d_idx, doc in enumerate(self.documents):
            angle = (2.0 * math.pi * d_idx) / n_docs
            radius = 8.5
            cx = round(radius * math.cos(angle), 3)
            cy = round(math.sin(angle * 2.0) * 2.6, 3)
            cz = round(radius * math.sin(angle), 3)
            color = palette[d_idx % len(palette)]
            doc_colors[doc.doc_id] = color
            doc_centers[doc.doc_id] = (cx, cy, cz)
            nodes.append(
                {
                    "id": doc.doc_id,
                    "label": doc.title,
                    "type": "document",
                    "doc_id": doc.doc_id,
                    "version": doc.version,
                    "format": doc.doc_format,
                    "color": color,
                    "position": [cx, cy, cz],
                    "size": 1.15,
                    "chunk_count": doc.chunk_count,
                }
            )

        # Link versioned specs (e.g. v1 -> v2)
        if "citerag-spec-v1" in doc_centers and "citerag-spec-v2" in doc_centers:
            edges.append({"source": "citerag-spec-v1", "target": "citerag-spec-v2", "type": "version"})

        # Place chunk nodes in a tilted orbital shell around their parent document
        per_doc_idx: dict[str, int] = {}
        for ch in self.chunks:
            local_i = per_doc_idx.get(ch.doc_id, 0)
            per_doc_idx[ch.doc_id] = local_i + 1
            cx, cy, cz = doc_centers.get(ch.doc_id, (0.0, 0.0, 0.0))
            orbit_r = 2.1 + (local_i % 3) * 0.85
            theta = local_i * 1.15
            phi = (local_i % 5 - 2) * 0.42
            x = round(cx + orbit_r * math.cos(theta) * math.cos(phi), 3)
            y = round(cy + orbit_r * math.sin(phi), 3)
            z = round(cz + orbit_r * math.sin(theta) * math.cos(phi), 3)
            nodes.append(
                {
                    "id": ch.id,
                    "label": ch.heading_path.split(" > ")[-1],
                    "heading_path": ch.heading_path,
                    "type": "chunk",
                    "chunk_type": ch.chunk_type,
                    "doc_id": ch.doc_id,
                    "version": ch.version,
                    "color": doc_colors.get(ch.doc_id, "#94a3b8"),
                    "position": [x, y, z],
                    "size": 0.46 if ch.chunk_type == "table" else 0.34,
                    "preview": ch.text[:180],
                }
            )
            edges.append({"source": ch.doc_id, "target": ch.id, "type": "contains"})
            if ch.prev_chunk_id:
                edges.append({"source": ch.prev_chunk_id, "target": ch.id, "type": "sequence"})

        return {
            "nodes": nodes,
            "edges": edges,
            "documents": [d.to_dict() for d in self.documents],
        }
