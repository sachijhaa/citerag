"""Vector store wrapper supporting Qdrant and a fast local disk cosine store fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.core.logging import get_logger
from app.retrieval.types import Chunk

logger = get_logger(__name__)


class VectorStore:
    """Stores L2-normalized dense embeddings with payload filtering (doc_id, version)."""

    def __init__(
        self,
        qdrant_enabled: bool = False,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: str = "",
        collection: str = "citerag_chunks",
    ) -> None:
        self.qdrant_enabled = qdrant_enabled
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.collection = collection
        self._client = None
        self.active_backend = "local_cosine"

        # Local disk-backed numpy index
        self.chunk_ids: list[str] = []
        self.doc_ids: list[str] = []
        self.versions: list[str] = []
        self.matrix: np.ndarray = np.zeros((0, 384), dtype=np.float32)

        if qdrant_enabled:
            self._init_qdrant()

    def _init_qdrant(self) -> None:
        try:
            from qdrant_client import QdrantClient

            kwargs: dict[str, Any] = {"url": self.qdrant_url}
            if self.qdrant_api_key:
                kwargs["api_key"] = self.qdrant_api_key
            self._client = QdrantClient(**kwargs)
            self._client.get_collections()
            self.active_backend = f"qdrant:{self.collection}"
            logger.info("Connected to Qdrant at %s", self.qdrant_url)
        except Exception as exc:
            logger.warning("Qdrant unavailable (%s); falling back to local_cosine store", exc)
            self._client = None
            self.active_backend = "local_cosine"

    def upsert_all(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunk_ids = [c.id for c in chunks]
        self.doc_ids = [c.doc_id for c in chunks]
        self.versions = [c.version for c in chunks]
        self.matrix = np.asarray(vectors, dtype=np.float32)

        if self._client is not None and len(chunks) > 0:
            try:
                from qdrant_client.models import (
                    Distance,
                    PayloadSchemaType,
                    PointStruct,
                    VectorParams,
                )

                dim = int(self.matrix.shape[1])
                self._client.recreate_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )
                self._client.create_payload_index(
                    collection_name=self.collection,
                    field_name="doc_id",
                    field_schema=PayloadSchemaType.KEYWORD,
                )
                self._client.create_payload_index(
                    collection_name=self.collection,
                    field_name="version",
                    field_schema=PayloadSchemaType.KEYWORD,
                )
                points = [
                    PointStruct(
                        id=idx,
                        vector=self.matrix[idx].tolist(),
                        payload={
                            "chunk_id": ch.id,
                            "doc_id": ch.doc_id,
                            "version": ch.version,
                            "title": ch.title,
                            "heading_path": ch.heading_path,
                            "page": ch.page,
                        },
                    )
                    for idx, ch in enumerate(chunks)
                ]
                self._client.upsert(collection_name=self.collection, points=points)
            except Exception as exc:
                logger.warning("Qdrant upsert failed (%s); keeping local_cosine copy", exc)

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 30,
        doc_ids: list[str] | None = None,
        version: str | None = None,
    ) -> list[tuple[str, float]]:
        if self._client is not None:
            try:
                from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

                must = []
                if doc_ids:
                    must.append(FieldCondition(key="doc_id", match=MatchAny(any=doc_ids)))
                if version:
                    must.append(FieldCondition(key="version", match=MatchValue(value=version)))
                q_filter = Filter(must=must) if must else None
                hits = self._client.search(
                    collection_name=self.collection,
                    query_vector=query_vec.tolist(),
                    limit=top_k,
                    query_filter=q_filter,
                )
                return [(str(h.payload["chunk_id"]), round(float(h.score), 6)) for h in hits if h.payload]
            except Exception as exc:
                logger.warning("Qdrant search failed (%s); using local_cosine", exc)

        if len(self.chunk_ids) == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        scores = self.matrix @ q

        doc_set = set(doc_ids) if doc_ids else None
        results: list[tuple[str, float]] = []
        for idx, score in enumerate(scores):
            if doc_set and self.doc_ids[idx] not in doc_set:
                continue
            if version and self.versions[idx] != version:
                continue
            results.append((self.chunk_ids[idx], round(float(score), 6)))

        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:top_k]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "dense_vectors.npy", self.matrix)
        meta = {
            "chunk_ids": self.chunk_ids,
            "doc_ids": self.doc_ids,
            "versions": self.versions,
        }
        (directory / "dense_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def load(self, directory: Path) -> None:
        vec_path = directory / "dense_vectors.npy"
        meta_path = directory / "dense_meta.json"
        if vec_path.exists() and meta_path.exists():
            self.matrix = np.load(vec_path)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.chunk_ids = list(meta["chunk_ids"])
            self.doc_ids = list(meta["doc_ids"])
            self.versions = list(meta["versions"])
