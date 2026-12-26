"""Unit tests for evaluation metrics and citation verification."""

from app.agent.verifier import parse_citations, verify_citations
from app.retrieval.types import Chunk, ScoredChunk
from eval.metrics import recall_at_k, reciprocal_rank


def test_recall_and_mrr():
    retrieved = ["doc-a", "doc-b", "doc-c"]
    gold = ["doc-b", "doc-d"]
    assert recall_at_k(retrieved, gold, k=5) == 0.5
    assert recall_at_k(retrieved, gold, k=1) == 0.0
    assert reciprocal_rank(retrieved, gold) == 0.5


def test_citation_parser_and_verifier():
    c1 = Chunk(
        id="c1",
        doc_id="d1",
        title="Retrieval Handbook",
        heading_path="RRF",
        text="Reciprocal Rank Fusion uses smoothing constant k = 60 to merge rankings.",
        embedded_text="Reciprocal Rank Fusion uses smoothing constant k = 60 to merge rankings.",
    )
    sc = ScoredChunk(chunk=c1, score=0.9, source="rerank")
    ans = (
        "Reciprocal Rank Fusion uses constant k = 60 to merge rankings [1]. "
        "Mars rovers transmit telemetry over nuclear microwave relays [1]."
    )
    assert parse_citations(ans) == [1]
    results, precision = verify_citations(ans, [sc], support_threshold=0.35)
    assert len(results) == 2
    assert results[0]["supported"] is True
    assert results[1]["supported"] is False
    assert precision == 0.5
