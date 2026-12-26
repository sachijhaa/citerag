"""Citation verification pass: checks each cited sentence against its exact source passage."""

from __future__ import annotations

import re
from typing import Any

from app.retrieval.embedder import tokenize_text
from app.retrieval.types import ScoredChunk

_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in", "for",
    "on", "with", "at", "by", "from", "as", "that", "this", "it", "be", "been", "not", "also",
    "such", "more", "than", "into", "over", "its", "their", "using", "used",
}
_CITE_RE = re.compile(r"\[(\d+)\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def parse_citations(text: str) -> list[int]:
    """Extract sorted unique 1-based citation numbers from answer text."""
    return sorted({int(m) for m in _CITE_RE.findall(text)})


def verify_citations(
    answer: str,
    passages: list[ScoredChunk],
    support_threshold: float = 0.25,
) -> tuple[list[dict[str, Any]], float]:
    """Verify every sentence carrying citations against the referenced passages.

    Returns:
        (per_claim_results, citation_precision)
    """
    if not answer.strip() or not passages:
        return [], 0.0

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(answer.strip()) if s.strip()]
    results: list[dict[str, Any]] = []
    supported_count = 0
    total_checked = 0

    for sent in sentences:
        cites = parse_citations(sent)
        if not cites:
            continue
        clean_sent = _CITE_RE.sub("", sent).strip()
        claim_tokens = {t for t in tokenize_text(clean_sent) if t not in _STOPWORDS and len(t) > 1}

        for cite_idx in cites:
            total_checked += 1
            if cite_idx < 1 or cite_idx > len(passages):
                results.append(
                    {
                        "sentence": sent,
                        "citation": cite_idx,
                        "supported": False,
                        "overlap_score": 0.0,
                        "reason": "out_of_range_citation",
                    }
                )
                continue

            passage = passages[cite_idx - 1]
            p_text = f"{passage.chunk.title} {passage.chunk.version} {passage.chunk.heading_path} {passage.chunk.text}"
            p_tokens = set(tokenize_text(p_text))
            if not claim_tokens:
                overlap = 0.0
            else:
                overlap = len(claim_tokens & p_tokens) / len(claim_tokens)

            is_supported = overlap >= support_threshold
            if is_supported:
                supported_count += 1

            results.append(
                {
                    "sentence": sent,
                    "citation": cite_idx,
                    "chunk_id": passage.chunk.id,
                    "supported": is_supported,
                    "overlap_score": round(overlap, 3),
                    "reason": "verified_passage_overlap" if is_supported else "insufficient_passage_support",
                }
            )

    precision = round(supported_count / total_checked, 4) if total_checked > 0 else 0.0
    return results, precision
