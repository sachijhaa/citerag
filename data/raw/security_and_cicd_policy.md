# Security, Docker & CI/CD Policy

Version: v1.5
Date: 2026-12-10
Source: https://docs.citerag.local/ops/security-cicd
Status: Active

## Secrets Hygiene

API keys (such as `GEMINI_API_KEY`, `GROQ_API_KEY`, and `LANGCHAIN_API_KEY`) must never be committed to version control. Local configuration lives in `.env`, which is listed inside `.gitignore`. Only `.env.example` containing blank placeholders is committed. If a secret is accidentally pushed, it must be rotated immediately rather than simply deleted in a follow-up commit.

## Containerization Standards

CiteRAG ships a one-command `docker-compose.yml` stack comprising four services:

| Service | Default Port | Responsibility | Persistence |
|---|---|---|---|
| `api` | `8000` | FastAPI backend, agent loop, SSE streaming, retrieval | Mounts prebuilt `data/processed` |
| `qdrant` | `6333` | Dense vector database with payload indexes | Named volume `qdrant_data` |
| `postgres` | `5432` | Chat logs, user feedback, and evaluation run history | Named volume `postgres_data` |
| `frontend` | `5173` / `80` | React + Vite + 3D Three.js observatory UI | Static bundle served via Nginx |

The backend `Dockerfile` uses a **multi-stage build** to minimize image size, runs as a **non-root user** (`citerag`), and ships pre-built index artifacts so container startup never blocks on corpus ingestion.

## GitHub Actions CI Pipeline

The CI workflow in `.github/workflows/ci.yml` executes on every pull request and push to `main`:

1. **Linting & formatting**: `ruff check` verifies Python style and catches unused imports or bug patterns.
2. **Unit & API tests**: `pytest` runs deterministic tests for the structure-aware chunker, RRF fusion, metrics math, citation parser, and SSE API sequence.
3. **Evaluation smoke gate**: Runs `python -m eval.run --mode hybrid_rerank --split smoke` and compares Recall@5 and Faithfulness against `eval/baseline.json`.
4. **Frontend build check**: Executes `npm run build` with TypeScript checking to prevent broken UI merges.

## Abuse Prevention & Cost Guardrails

Public portfolio demos face automated scrapers and unexpected token spikes. CiteRAG defends against runaway spend through four layered controls:

- Hard per-IP rate limiting at 30 requests per minute (`CRAG-201`).
- Maximum prompt context capped strictly to the top 5–8 trimmed evidence passages.
- Agent loop bounded to 2 retries, 6 model calls, and 4500 tokens per request (`CRAG-212`).
- Disk-backed LLM prompt-hash cache during evaluation runs so repeated ablations cost zero extra API calls.
