# Hybrid Retrieval, RRF & Reranking Handbook

Version: v1.4
Date: 2026-11-28
Source: https://docs.citerag.local/engineering/retrieval-handbook
Status: Active

## Why Single Vector Search Fails

Dense embedding models compress meaning into fixed-dimension vectors, which excel at paraphrase and conceptual matching. However, embeddings consistently underperform on exact identifiers, version strings (like `v1.0` vs `v2.0`), numeric thresholds, acronyms, and rare error codes such as `CRAG-212` or `HNSW-409`. Combining dense vectors with lexical BM25 recovers exact matches that dense search misses.

## BM25 Keyword Search

BM25 (Best Matching 25) scores passages using term frequency saturation and inverse document frequency (IDF), normalized by document length. Typical default parameters are `k1 = 1.5` and `b = 0.75`. For corpora up to tens of thousands of chunks, an in-memory BM25 index serialized to disk is fast, zero-cost, and avoids running an external OpenSearch cluster.

## Reciprocal Rank Fusion (RRF)

Because dense cosine similarity scores (typically `0.0` to `1.0`) and BM25 scores (unbounded positive floats) live on incompatible scales, summing raw scores introduces bias. Reciprocal Rank Fusion combines rankings cleanly using:

`RRF_score(d) = sum over lists L of 1 / (k + rank_L(d))`

The standard smoothing constant is `k = 60`, which prevents a rank-1 result from a single noisy retriever from overwhelmingly dominating a document ranked consistently near the top by both dense and BM25 search.

## Cross-Encoder Reranking

Bi-encoders encode queries and documents separately, enabling fast approximate search but preventing token-level interaction. A cross-encoder processes the concatenated `(query, passage)` pair through full transformer attention, capturing fine-grained relevance signals.

Because cross-encoders are computationally heavier on CPU, CiteRAG only reranks the top `30` fused candidates and returns the top `5` to `8` passages to the generator. Typical open-source models include `BAAI/bge-reranker-base` or lightweight CPU-friendly `ms-marco-MiniLM-L-6-v2` variants.

## Vector Database Selection & HNSW Parameters

| Vector Backend | Best Use Case | Cost / Deployment | Key Configuration |
|---|---|---|---|
| Qdrant | Production RAG with payload filtering | Open-source Docker or free cloud tier | Cosine distance, payload indexes on `doc_id` and `version` |
| pgvector | Teams preferring a single Postgres DB | Included in Postgres extension | IVFFlat or HNSW index |
| FAISS | Offline experiments and benchmarking | Local Python library | No built-in metadata filtering or persistence server |
| Local Numpy Store | Zero-setup demos and CI smoke tests | Built-in disk artifact | Exact cosine similarity on normalized vectors |

Recommended HNSW baseline settings for Qdrant collections are `m = 16`, `ef_construct = 100`, and query-time `hnsw_ef = 64` to balance recall and memory on free-tier hosts.

## Common Retrieval Error Codes

- `HNSW-409`: Collection vector dimension conflicts with incoming embedding dimension.
- `BM25-302`: Serialized BM25 index version mismatch; rebuild index with `scripts/build_index.py`.
- `RERANK-503`: Cross-encoder model unavailable or exceeded CPU latency budget; system degrades cleanly to fused RRF order.
