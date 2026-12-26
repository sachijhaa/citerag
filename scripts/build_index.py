"""Offline index builder: embeds chunks into vector store + builds persisted BM25 index.

Usage: python scripts/build_index.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedder import Embedder
from app.retrieval.types import Chunk
from app.retrieval.vector_store import VectorStore
from scripts.ingest import run_ingestion


def build_all_indexes() -> None:
    settings = get_settings()
    processed_dir = settings.processed_dir
    chunks_file = processed_dir / "chunks.jsonl"

    if not chunks_file.exists():
        chunks, _docs = run_ingestion()
    else:
        chunks = [
            Chunk.from_dict(json.loads(line))
            for line in chunks_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    texts = [c.embedded_text for c in chunks]
    chunk_ids = [c.id for c in chunks]

    # 1. Fit & encode dense embeddings (normalized float32)
    embedder = Embedder(
        backend=settings.embedding_backend,
        model_name=settings.embedding_model,
    )
    embedder.fit(texts)
    vectors = embedder.encode(texts, batch_size=32)
    embedder.save_state(processed_dir)

    # 2. Save dense vector store (Qdrant if enabled + local disk numpy backup)
    vstore = VectorStore(
        qdrant_enabled=settings.qdrant_enabled,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        collection=settings.qdrant_collection,
    )
    vstore.upsert_all(chunks, vectors)
    vstore.save(processed_dir)

    # 3. Build & persist BM25 keyword index from the exact same chunks
    bm25 = BM25Index(k1=1.5, b=0.75)
    bm25.build(chunk_ids, texts)
    bm25.save(processed_dir / "bm25_index.json")

    print(
        f"Built indexes for {len(chunks)} chunks | "
        f"embedder={embedder.active_backend} (dim={vectors.shape[1]}) | "
        f"vector_store={vstore.active_backend} | bm25=bm25_index.json"
    )


if __name__ == "__main__":
    build_all_indexes()
