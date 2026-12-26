# Engineering Decisions Log

| Decision | Choice | Why | Tradeoff / Upgrade Path |
|---|---|---|---|
| **Chunking** | Structure-aware by heading, keeping tables intact & repeating headers | Fixed-size splits cut Markdown tables mid-row and drop section context | Slightly more parser code; compare against fixed-size in ablations |
| **Hybrid retrieval** | Dense + BM25Okapi fused with RRF (`k=60`) | Dense misses exact codes (`CRAG-212`, `HNSW-409`) and versions (`v1.0` vs `v2.0`) | In-memory BM25 suits tens of thousands of chunks; upgrade to Qdrant sparse/OpenSearch at 1M+ |
| **Reranking** | Top-30 fused candidates -> top-6 passages | Captures query-passage interaction without slowing CPU | Swap `RERANKER_BACKEND=cross_encoder` for `BAAI/bge-reranker-base` on GPU/larger RAM |
| **Free-tier zero-setup defaults** | Local 384-d TF-IDF hashed embedder + lightweight cross-scorer + deterministic extractive grounded engine | Runs offline immediately with zero API keys, zero downloads, and reproducible CI | Set `GEMINI_API_KEY`, `GROQ_API_KEY`, or `OLLAMA_BASE_URL` and `EMBEDDING_BACKEND=sentence_transformers` to upgrade |
| **SSE transport** | `fetch` + `ReadableStream` over `POST /api/ask` | Standard `EventSource` cannot send HTTP POST JSON bodies | Slightly more client parsing code than `EventSource` |
| **Abstention** | Threshold + lexical anchor check across retries, returning `CRAG-220` | Refusing unanswerable questions avoids fluent hallucinations | Must report both correct refusals and wrong refusals |
| **3D Visualization** | Pure Three.js WebGL orbital constellation | Zero React peer-dep conflicts, 60fps rendering, direct raycasting, live query laser beams | Requires WebGL support; degrades gracefully with glass UI |
| **CI Evaluation Gate** | Deterministic smoke eval vs `eval/baseline.json` (±0.05 tolerance) | Free, fast, repeatable regression protection on every PR | Pair with periodic full-corpus RAGAS LLM-as-a-judge runs |
