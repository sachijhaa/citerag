# FastAPI & Async Python Production Guide

Version: v2.1
Date: 2026-11-04
Source: https://docs.citerag.local/engineering/fastapi-guide
Status: Active

## Why FastAPI for RAG Services

FastAPI provides native async I/O, Pydantic v2 request/response validation, and automatic OpenAPI documentation at `/docs`. For retrieval-augmented systems, async endpoints prevent slow external LLM calls and database writes from blocking concurrent health checks or document browsing requests.

## Streaming Responses Over SSE

CiteRAG streams answers using Server-Sent Events (SSE) over `POST /api/ask` instead of browser `EventSource`, because standard `EventSource` cannot send HTTP `POST` request bodies. The React client consumes the stream with `fetch` and `ReadableStream`.

### Required SSE Event Sequence

| Event Name | Payload Purpose | Order |
|---|---|---|
| `status` | Announces pipeline stage transitions (routing, retrieving, reranking, verifying) | Repeated during run |
| `sources` | Delivers ranked passage metadata, chunk IDs, heading paths, and scores | Before first token |
| `token` | Streams answer text incrementally for low time-to-first-token (TTFT) | Repeated |
| `trace` | Emits full retrieval trace, rewritten queries, score comparisons, and cost telemetry | After verification |
| `done` | Finalizes the response with `answer_id`, abstention flag, and summary timings | Terminal success |
| `error` | Reports structured error code and message if execution fails | Terminal error |

## Core REST API Endpoints

- `POST /api/ask`: Accepts `question`, `mode` (`dense`, `bm25`, `hybrid`, `hybrid_rerank`, `agent`), and optional `doc_ids` or `version` filters.
- `GET /api/documents`: Lists all ingested corpus documents with format, version, date, and chunk counts.
- `GET /api/chunks/{id}`: Returns exact chunk text, metadata, and adjacent sibling chunk IDs for the source viewer.
- `GET /api/graph`: Returns the 3D knowledge graph payload containing document clusters, chunk coordinates, and edges.
- `POST /api/feedback`: Records user thumbs up/down feedback with `answer_id` and optional comment.
- `GET /api/eval/latest`: Serves the latest committed evaluation metrics and ablation table for the dashboard.
- `GET /health`: Reports service readiness, loaded index chunk count, vector backend, and active LLM provider.

## Validation, Request Limits, and Rate Limiting

Public demo deployments must protect free-tier LLM quotas from abuse. FastAPI middleware enforces strict boundaries before invoking the agent graph:

- Maximum request body size: `16 KB`.
- Maximum question length: `600 characters` (returns `CRAG-204` / HTTP 422).
- Per-IP sliding-window rate limit: `30 requests per minute` (returns `CRAG-201` / HTTP 429).
- Daily global safety cap: configurable via `DAILY_BUDGET_CAP` environment variable.
- CORS origins are explicitly allow-listed rather than wildcarded in production.

## Model Lifecycle Optimization

Embedding and reranker models are loaded exactly once during application startup inside the FastAPI lifespan context manager and kept resident in memory. Models must never be instantiated inside individual request handlers, because reloading weights per query adds 1,500 to 4,000 ms of unnecessary cold overhead.
