"""Unit tests for structure-aware chunking and table preservation."""

from app.retrieval.chunker import chunk_document_structure_aware, chunk_table


def test_table_kept_intact_when_small():
    table = "| Key | Value |\n| --- | --- |\n| k1 | 1.5 |\n| b | 0.75 |"
    parts = chunk_table(table, max_tokens=200)
    assert len(parts) == 1
    assert "k1" in parts[0] and "0.75" in parts[0]


def test_large_table_repeats_header():
    rows = "\n".join(f"| CODE-{i} | Description of operational error number {i} |" for i in range(40))
    table = f"| Code | Meaning |\n| --- | --- |\n{rows}"
    parts = chunk_table(table, max_tokens=80)
    assert len(parts) > 1
    for part in parts:
        assert part.startswith("| Code | Meaning |")


def test_structure_aware_heading_path_and_neighbours():
    md = (
        "# Platform Spec\n\n"
        "Version: v2.0\n\n"
        "## Retrieval\n\n"
        "Hybrid search combines dense cosine similarity and BM25 keyword scores.\n\n"
        "| Param | Value |\n| --- | --- |\n| RRF k | 60 |\n\n"
        "## Security\n\n"
        "Rate limiting blocks abusive clients at 30 requests per minute.\n"
    )
    chunks = chunk_document_structure_aware(md, doc_id="spec", title="Platform Spec", version="v2.0")
    assert len(chunks) >= 3
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert "Platform Spec > Retrieval" in table_chunks[0].heading_path
    assert table_chunks[0].embedded_text.startswith("[Platform Spec | v2.0]")
    assert chunks[0].prev_chunk_id is None
    assert chunks[0].next_chunk_id == chunks[1].id
    assert chunks[-1].next_chunk_id is None
