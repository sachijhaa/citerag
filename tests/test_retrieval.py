"""Unit tests for Reciprocal Rank Fusion and query decomposition."""

from app.agent.graph import decompose_question
from app.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_boosts_shared_documents():
    dense = [("d1", 0.9), ("d2", 0.8), ("d3", 0.7)]
    bm25 = [("d2", 14.0), ("d4", 12.0), ("d1", 8.0)]
    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_n=5)
    top_ids = [doc_id for doc_id, _ in fused]
    # d1 (rank 1+3) and d2 (rank 2+1) must outrank single-list entries
    assert set(top_ids[:2]) == {"d1", "d2"}


def test_rrf_deduplicates_within_single_list():
    dup_list = [("a", 1.0), ("a", 0.9), ("b", 0.8)]
    fused = dict(reciprocal_rank_fusion([dup_list], k=60))
    assert abs(fused["a"] - (1 / 61)) < 1e-5
    assert abs(fused["b"] - (1 / 62)) < 1e-5


def test_version_comparison_decomposes():
    queries, is_multi = decompose_question(
        "Compare chunking strategy between CiteRAG v1.0 and v2.0."
    )
    assert is_multi is True
    assert len(queries) == 2
