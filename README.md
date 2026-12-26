# CiteRAG — 3D Agentic Knowledge Copilot with an Evaluation Harness

CiteRAG is a citation-grounded, agentic RAG system over a versioned multi-format technical corpus (Markdown + HTML + PDF support). Instead of single-shot vector search and unchecked answers, it **decomposes/rewrites questions**, runs **hybrid retrieval (dense + BM25)** fused with **Reciprocal Rank Fusion**, **reranks** the top candidates, **grades evidence**, **answers with clickable numbered citations**, **verifies every cited claim**, and **abstains when evidence is missing**. Every stage is measured on a **66-question golden set** with an automated **CI evaluation gate**.

Its UI is an interactive **3D Spatial Knowledge Observatory** built with **React + TypeScript + Tailwind CSS + Three.js**, where every document and chunk orbits as a clickable node and live retrieval beams illuminate cited passages in real time.

## Key Differentiators

- **Structure-aware chunking**: respects heading boundaries, keeps small tables intact as Markdown chunks, repeats headers when splitting large tables, prepends heading paths, and tracks SHA-256 content hashes.
- **Switchable retrieval pipeline**: toggle live between `Dense`, `BM25`, `Hybrid (RRF)`, `Hybrid + Rerank`, and `Full Agent` — including **side-by-side live comparison**.
- **Tested abstention**: 15 of 66 golden questions are intentionally unanswerable; both correct refusal rate and wrong refusal rate are measured.
- **Citation verification pass**: every sentence with a `[1]`, `[2]` citation is checked against its source passage; unsupported claims are flagged (`CRAG-231`).
- **Retrieval Trace Drawer**: shows rewritten/decomposed queries, dense/BM25 ranks, RRF/rerank scores, pipeline stage timings, tokens, model calls, and estimated cost per query.
- **3D Knowledge Atlas**: drag to orbit, scroll to zoom, filter by document, and click glowing spheres (prose) or rotating cubes (tables) to inspect exact passages.
- **Free-tier & zero-setup ready**: works immediately offline using built-in lightweight defaults, with drop-in upgrades for **Gemini Free Tier**, **Groq Free Tier**, **Ollama**, **Qdrant**, **PostgreSQL**, **sentence-transformers (`bge-small-en-v1.5`)**, **BGE reranker**, and **LangSmith**.

## Architecture

See [docs/architecture.md](docs/architecture.md) and [docs/decisions.md](docs/decisions.md) for full Mermaid diagrams and engineering tradeoffs.

```
citerag/
├── app/
│   ├── api/            # FastAPI routers, Pydantic v2 schemas, SSE streaming, rate limiter
│   ├── agent/          # State machine (route, rewrite/decompose, retrieve, grade, generate, verify)
│   ├── retrieval/      # Structure-aware chunker, embedder, Qdrant/cosine store, BM25, RRF, reranker
│   ├── llm/            # Provider-agnostic LLMClient + disk prompt-hash cache + backoff retries
│   └── core/           # Typed config, logging, SQLAlchemy DB, latency/cost telemetry
├── data/
│   ├── SOURCES.md      # Corpus provenance, versions, licences
│   ├── raw/            # Versioned Markdown + HTML corpus with tables & error codes
│   └── processed/      # Prebuilt chunks, dense vectors, BM25 index
├── eval/
│   ├── golden_set.jsonl # 66 hand-crafted questions (36 single, 15 multi-doc, 15 unanswerable)
│   ├── metrics.py       # Recall@k, MRR, faithfulness, relevance
│   ├── run.py           # CLI evaluation & ablation runner
│   ├── ci_gate.py       # PR quality gate vs eval/baseline.json
│   └── baseline.json    # Committed regression threshold
├── frontend/            # React + Vite + TypeScript + Tailwind + Three.js 3D Observatory
├── scripts/             # ingest.py, build_index.py
├── tests/               # Unit & API SSE integration tests
├── docker-compose.yml   # One-command stack (api, qdrant, postgres, frontend)
├── Dockerfile           # Multi-stage, non-root user, prebuilt index
└── .github/workflows/ci.yml
```

## Quick Start (Local, Free, Zero API Keys Required)

### 1. Backend
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

# Ingest corpus & build precomputed indexes
python scripts/ingest.py
python scripts/build_index.py

# Run unit + API integration tests
pytest

# Run full ablation matrix across all 5 modes
python -m eval.run --compare --split all

# Start FastAPI server (auto docs at http://localhost:8000/docs)
uvicorn app.api.main:app --reload --port 8000
```

### 2. Frontend (3D Observatory)
```bash
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

### 3. Docker Compose (Full Stack with Qdrant + Postgres)
```bash
docker compose up --build
```

## Optional Free-Tier Upgrades (via `.env`)

Copy `.env.example` to `.env` to enable:
- **Gemini Free Tier**: set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...`
- **Groq Free Tier**: set `LLM_PROVIDER=groq` and `GROQ_API_KEY=...`
- **Ollama (local)**: set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=llama3.2:3b`
- **Qdrant Vector DB**: set `QDRANT_ENABLED=true` and `QDRANT_URL=http://localhost:6333`
- **LangSmith Tracing**: set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY=...`
- **BGE Embeddings & Reranker**: `pip install -e ".[ml]"`, set `EMBEDDING_BACKEND=sentence_transformers` and `RERANKER_BACKEND=cross_encoder`

## Evaluation & CI Gate

Run the evaluation harness anytime:
```bash
python -m eval.run --compare --split all
python -m eval.run --mode hybrid_rerank --split smoke --output eval/results/ci_smoke.json
python -m eval.ci_gate --baseline eval/baseline.json --candidate eval/results/ci_smoke.json --tolerance 0.05
```
