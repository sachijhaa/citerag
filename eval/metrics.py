"""Retrieval, grounding, abstention, and latency metrics for CiteRAG."""

from __future__ import annotations

from app.retrieval.embedder import tokenize_text


def recall_at_k(retrieved_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """Fraction of gold relevant document IDs found inside the top-k retrieved results."""
    if not gold_doc_ids:
        return 0.0
    top_k = set(retrieved_doc_ids[:k])
    hits = sum(1 for g in set(gold_doc_ids) if g in top_k)
    return hits / len(set(gold_doc_ids))


def reciprocal_rank(retrieved_doc_ids: list[str], gold_doc_ids: list[str]) -> float:
    """1 / rank of the first relevant gold document (0.0 if absent)."""
    gold = set(gold_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def token_f1_faithfulness(answer: str, evidence_texts: list[str]) -> float:
    """Deterministic lexical faithfulness proxy: share of answer content tokens grounded in evidence.

    In full hosted evaluations this is paired with RAGAS / cross-model LLM-as-a-judge.
    """
    stops = {
        "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in", "for",
        "on", "with", "at", "by", "from", "as", "that", "this", "it", "be", "been", "not",
        "their", "its", "can", "also", "more", "than", "into", "over", "using", "used",
    }
    ans_tokens = [t for t in tokenize_text(answer) if t not in stops and len(t) > 1]
    if not ans_tokens:
        return 0.0
    ev_set: set[str] = set()
    for txt in evidence_texts:
        ev_set.update(tokenize_text(txt))
    grounded = sum(1 for t in ans_tokens if t in ev_set)
    return round(grounded / len(ans_tokens), 4)


def answer_relevance_score(question: str, answer: str) -> float:
    """Deterministic question-answer alignment proxy using content-term recall."""
    stops = {
        "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in", "for",
        "on", "with", "at", "by", "from", "as", "what", "how", "why", "when", "where", "which",
        "does", "do", "did", "can", "could", "should", "would", "be", "been", "it", "that", "this",
    }
    q_tokens = {t for t in tokenize_text(question) if t not in stops and len(t) > 1}
    if not q_tokens:
        return 0.0
    a_tokens = set(tokenize_text(answer))
    return round(len(q_tokens & a_tokens) / len(q_tokens), 4)
