"""Reranker adapter: BGE cross-encoder (optional) + optimized lightweight lexical/semantic reranker."""

from __future__ import annotations

import re

from app.core.logging import get_logger
from app.retrieval.embedder import tokenize_text
from app.retrieval.types import ScoredChunk

logger = get_logger(__name__)

_CODE_RE = re.compile(r"\b[A-Z]{2,}-\d{2,4}\b|\bv\d+(?:\.\d+)?\b", re.I)
_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in", "for",
    "on", "with", "at", "by", "from", "as", "what", "how", "why", "when", "where", "which",
    "does", "do", "did", "can", "could", "should", "would", "be", "been", "it", "that", "this",
    "than", "then", "not", "no", "into", "about", "its", "their", "they", "them",
}


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize_text(text) if t not in _STOPWORDS and len(t) > 1]


class Reranker:
    """Reranks top fused candidates (typically ~30) down to the top 5-8 passages."""

    def __init__(self, backend: str = "auto", model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model_name = model_name
        self._cross_encoder = None
        self.active_backend = "lightweight_cross_scorer"

        if backend == "cross_encoder":
            self._try_load_cross_encoder()

    def _try_load_cross_encoder(self) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(self.model_name)
            self.active_backend = f"cross_encoder:{self.model_name}"
            logger.info("Loaded cross-encoder reranker: %s", self.model_name)
        except Exception as exc:
            logger.warning("Falling back to lightweight reranker (%s)", exc)
            self._cross_encoder = None
            self.active_backend = "lightweight_cross_scorer"

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int = 6) -> list[ScoredChunk]:
        if not candidates:
            return []

        if self._cross_encoder is not None:
            pairs = [(query, c.chunk.embedded_text[:1800]) for c in candidates]
            raw_scores = self._cross_encoder.predict(pairs)
            reranked: list[ScoredChunk] = []
            for cand, rs in zip(candidates, raw_scores, strict=False):
                # Sigmoid normalization into 0..1
                import math

                val = 1.0 / (1.0 + math.exp(-float(rs)))
                cand.rerank_score = val
                cand.score = val
                cand.source = "rerank"
                reranked.append(cand)
            reranked.sort(key=lambda c: c.score, reverse=True)
            return reranked[:top_k]

        return self._lightweight_rerank(query, candidates, top_k=top_k)

    def _lightweight_rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        """Fast query-passage interaction scorer modeling:
        - Content token coverage (recall of query concepts inside passage)
        - Bigram proximity match
        - Exact identifier / error-code / version boost (e.g. CRAG-212, v2.0)
        - Heading path alignment bonus
        - Mild prior from dense + RRF score
        """
        q_tokens = _content_tokens(query)
        q_set = set(q_tokens)
        q_bigrams = {f"{q_tokens[i]}_{q_tokens[i+1]}" for i in range(len(q_tokens) - 1)}
        q_codes = {m.lower() for m in _CODE_RE.findall(query)}

        scored: list[ScoredChunk] = []
        for cand in candidates:
            body_text = cand.chunk.text
            head_text = f"{cand.chunk.title} {cand.chunk.version} {cand.chunk.heading_path}"
            body_tokens = _content_tokens(body_text)
            head_tokens = _content_tokens(head_text)
            all_tokens = head_tokens + body_tokens
            all_set = set(all_tokens)
            head_set = set(head_tokens)

            if not q_set:
                coverage = 0.0
            else:
                coverage = len(q_set & all_set) / len(q_set)

            heading_cov = (len(q_set & head_set) / len(q_set)) if q_set else 0.0

            all_bigrams = {f"{all_tokens[i]}_{all_tokens[i+1]}" for i in range(len(all_tokens) - 1)}
            bigram_hit = (len(q_bigrams & all_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

            # Exact error code / version match (high precision signal!)
            if q_codes:
                p_lower = (head_text + " " + body_text).lower()
                code_hits = sum(1 for c in q_codes if c in p_lower)
                code_score = code_hits / len(q_codes)
            else:
                code_score = 0.0

            dense_prior = max(0.0, min(1.0, cand.dense_score or 0.0))
            rrf_prior = max(0.0, min(1.0, (cand.rrf_score or 0.0) * 30.0))

            # Combined normalized score in [0, 1]
            if q_codes:
                combined = (
                    0.34 * coverage
                    + 0.24 * code_score
                    + 0.14 * bigram_hit
                    + 0.10 * heading_cov
                    + 0.10 * dense_prior
                    + 0.08 * rrf_prior
                )
            else:
                combined = (
                    0.42 * coverage
                    + 0.18 * bigram_hit
                    + 0.12 * heading_cov
                    + 0.16 * dense_prior
                    + 0.12 * rrf_prior
                )

            # Bonus when both dense and BM25 retrieved the chunk
            if cand.dense_rank is not None and cand.bm25_rank is not None:
                combined += 0.06

            combined = max(0.0, min(0.99, combined))
            cand.rerank_score = round(combined, 4)
            cand.score = round(combined, 4)
            cand.source = "rerank"
            scored.append(cand)

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]
