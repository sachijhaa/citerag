# CiteRAG Architecture

## Offline Pipeline (Run Once per Corpus Update)

```mermaid
flowchart LR
    Docs["Raw Corpus (MD / HTML / PDF)"] --> Parser["Structure-Aware Parser"]
    Parser --> Chunker["Section & Table Chunker (heading path + SHA-256 hash)"]
    Chunker --> Embed["Dense Embedder (BGE-small / local 384-d TF-IDF)"]
    Chunker --> BM25["BM25Okapi Index (exact terms & error codes)"]
    Embed --> VStore["Vector Store (Qdrant / local cosine store)"]
    VStore --> Artifacts["data/processed/"]
    BM25 --> Artifacts
```

## Online Pipeline (Per Question over SSE)

```mermaid
flowchart TD
    UI["3D React + Three.js Observatory"] -->|"POST /api/ask (SSE)"| API["FastAPI + Rate Limiter"]
    API --> Route["1. Route (scope check)"]
    Route -->|decline| Abstain["Abstain (CRAG-220)"]
    Route -->|proceed| Rewrite["2. Rewrite / Decompose (1-3 queries)"]
    Rewrite --> Retrieve["3. Hybrid Retrieve (Dense top-30 + BM25 top-30)"]
    Retrieve --> Fuse["4. Reciprocal Rank Fusion (k=60)"]
    Fuse --> Rerank["5. Rerank (~30 -> top 6 passages)"]
    Rerank --> Grade{"6. Evidence Grade"}
    Grade -->|"weak & retries < 2"| Rewrite
    Grade -->|"exhausted"| Abstain
    Grade -->|strong| Gen["7. Generate Cited Answer (temp 0)"]
    Gen --> Verify["8. Verify Citations (claim overlap)"]
    Verify --> Stream["9. Stream tokens + sources + trace + 3D highlight"]
```

## Cross-Cutting Concerns

- **Budgets**: max 2 retries, max 6 model calls, max 4,500 tokens per request (`CRAG-212`).
- **Rate limiting**: sliding-window 30 requests/minute per IP (`CRAG-201`).
- **Caching**: SHA-256 prompt-hash disk cache for LLM calls during evaluation.
- **Persistence**: SQLAlchemy supporting SQLite locally and PostgreSQL in Docker Compose.
- **Observability**: Per-stage timings, tokens, estimated cost, and optional LangSmith tracing.
