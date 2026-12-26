"""Reciprocal Rank Fusion (RRF) for merging heterogeneous retrieval rankings."""

from __future__ import annotations


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
    top_n: int = 30,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked result lists using RRF: score = sum(1 / (k + rank)).

    Rank is 1-indexed per standard RRF convention.
    """
    fused: dict[str, float] = {}
    for results in ranked_lists:
        seen_in_list: set[str] = set()
        rank = 1
        for doc_id, _score in results:
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
            rank += 1

    ordered = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
    return [(doc_id, round(score, 6)) for doc_id, score in ordered[:top_n]]
