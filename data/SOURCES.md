# Corpus Sources & Provenance

All documents in `data/raw/` are curated, permissively licensed technical references created for **CiteRAG** under the MIT License. They intentionally include:

- **Versioned documents** (`v1.0` vs `v2.0`) to evaluate multi-document version comparison questions.
- **Structured Markdown tables** containing exact error codes, latency numbers, thresholds, and resource limits to test structure-aware chunking and keyword (BM25) retrieval.
- **HTML documents** alongside Markdown documents to demonstrate multi-format ingestion with heading paths and metadata preservation.
- **Clear domain boundaries** so unanswerable out-of-corpus questions can be evaluated honestly for abstention behavior.

| Doc ID | File | Format | Version | Date | License | Topic |
|---|---|---|---|---|---|---|
| `citerag-spec-v1` | `citerag_platform_v1.md` | Markdown | v1.0 | 2026-06-15 | MIT | Early baseline RAG platform spec, limits, single-vector retrieval |
| `citerag-spec-v2` | `citerag_platform_v2.md` | Markdown | v2.0 | 2026-12-19 | MIT | Upgraded hybrid RRF + reranking + agentic loop + verification spec |
| `fastapi-ops` | `fastapi_production_guide.md` | Markdown | v2.1 | 2026-11-04 | MIT | FastAPI async patterns, SSE streaming, error codes, rate limiting |
| `retrieval-handbook` | `hybrid_retrieval_handbook.md` | Markdown | v1.4 | 2026-11-28 | MIT | Dense embeddings, BM25, RRF math, HNSW tuning, cross-encoder reranking |
| `eval-methodology` | `evaluation_ragas_guide.md` | Markdown | v1.2 | 2026-12-02 | MIT | Golden sets, Recall@k, MRR, RAGAS faithfulness, abstention, CI gates |
| `security-cicd` | `security_and_cicd_policy.md` | Markdown | v1.5 | 2026-12-10 | MIT | Secrets hygiene, Docker multi-stage builds, non-root users, abuse caps |
| `deployment-freetier` | `deployment_freetier_guide.html` | HTML | v1.3 | 2026-12-12 | MIT | Free-tier cloud hosting limits, cold starts, RAM budgets, monitoring |

> **Redistribution note**: All files are original synthetic-curated technical documentation written specifically for this repository. Download/author date: `2026-12-25`. No proprietary or copyrighted third-party PDFs are redistributed.
