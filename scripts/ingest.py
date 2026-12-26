"""Offline ingestion script: parses raw MD/HTML/PDF docs into structure-aware chunks.

Uses SHA-256 content hashes so unchanged documents can be detected and skipped cleanly.
Usage: python scripts/ingest.py [--target-tokens 380]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.retrieval.chunker import (
    chunk_document_structure_aware,
    doc_id_from_path,
    parse_file_to_markdown,
    sha256_text,
)
from app.retrieval.types import Chunk, DocumentMeta

SUPPORTED_EXTS = {".md", ".markdown", ".html", ".htm", ".pdf"}


def run_ingestion(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    target_tokens: int | None = None,
    overlap_ratio: float | None = None,
) -> tuple[list[Chunk], list[DocumentMeta]]:
    settings = get_settings()
    raw_path = raw_dir or settings.raw_docs_dir
    out_path = processed_dir or settings.processed_dir
    t_tokens = target_tokens or settings.chunk_target_tokens
    o_ratio = overlap_ratio if overlap_ratio is not None else settings.chunk_overlap_ratio

    out_path.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)

    all_chunks: list[Chunk] = []
    documents: list[DocumentMeta] = []

    for fpath in files:
        md_text, meta = parse_file_to_markdown(fpath)
        doc_id = doc_id_from_path(fpath)
        doc_hash = sha256_text(md_text)

        chunks = chunk_document_structure_aware(
            markdown_text=md_text,
            doc_id=doc_id,
            title=meta["title"],
            version=meta.get("version", "v1.0"),
            date=meta.get("date", ""),
            source_url=meta.get("source_url", ""),
            doc_format=meta.get("doc_format", "md"),
            target_tokens=t_tokens,
            overlap_ratio=o_ratio,
        )

        headings = list(dict.fromkeys(c.heading_path.split(" > ")[-1] for c in chunks))
        table_count = sum(1 for c in chunks if c.chunk_type == "table")
        documents.append(
            DocumentMeta(
                doc_id=doc_id,
                title=meta["title"],
                filename=fpath.name,
                doc_format=meta.get("doc_format", "md"),
                version=meta.get("version", "v1.0"),
                date=meta.get("date", ""),
                source_url=meta.get("source_url", ""),
                chunk_count=len(chunks),
                table_count=table_count,
                content_hash=doc_hash,
                headings=headings,
            )
        )
        all_chunks.extend(chunks)

    chunks_file = out_path / "chunks.jsonl"
    with chunks_file.open("w", encoding="utf-8") as fh:
        for ch in all_chunks:
            fh.write(json.dumps(ch.to_dict()) + "\n")

    docs_file = out_path / "documents.json"
    docs_file.write_text(json.dumps([d.to_dict() for d in documents], indent=2), encoding="utf-8")

    print(f"Ingested {len(documents)} documents -> {len(all_chunks)} chunks saved to {chunks_file}")
    return all_chunks, documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest CiteRAG raw corpus into chunks.")
    parser.add_argument("--target-tokens", type=int, default=None)
    parser.add_argument("--overlap-ratio", type=float, default=None)
    args = parser.parse_args()
    run_ingestion(target_tokens=args.target_tokens, overlap_ratio=args.overlap_ratio)


if __name__ == "__main__":
    main()
