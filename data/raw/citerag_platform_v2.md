# CiteRAG Platform Specification v2.0

Version: v2.0
Date: 2026-12-19
Source: https://docs.citerag.local/specs/v2
Status: Current Production Specification

## Overview

CiteRAG v2.0 is a citation-grounded, agentic knowledge copilot with an automated evaluation harness. Unlike v1.0, every design decision is measured against a versioned golden set and enforced by a continuous integration (CI) quality gate so retrieval and faithfulness cannot silently regress.

## Structure-Aware Chunking Policy

In v2.0, parsing extracts text alongside heading paths, page numbers, source URLs, and version dates. Chunks target 300 to 500 tokens (default 380 tokens) with 10 to 15 percent overlap (default 12 percent) and never cross a heading boundary. Each chunk stores a SHA-256 content hash so unchanged documents are skipped on re-ingestion. Small tables stay intact as single Markdown chunks, while large tables split by row groups with the header row repeated on every chunk. The full heading path is prepended before embedding.

## Hybrid Retrieval and Reranking Pipeline

CiteRAG v2.0 replaces single-vector lookup with a multi-stage retrieval funnel:

1. Query rewriting or decomposition splits multi-part questions into 1 to 3 targeted search queries.
2. Parallel hybrid search retrieves top-30 candidates from dense cosine vectors and top-30 candidates from BM25 keyword search per query.
3. Reciprocal Rank Fusion (RRF) merges candidate rankings using `score = sum(1 / (60 + rank))` without requiring comparable score scales.
4. A cross-encoder reranker scores the top ~30 fused candidates and preserves the top 5 to 8 evidence passages.

## Agentic Loop and Hard Budgets

The online pipeline is orchestrated as an explicit LangGraph state machine with nodes: `route`, `rewrite_decompose`, `retrieve`, `fuse_rerank`, `grade`, `generate`, `verify`, and `finish`. To prevent runaway API costs, strict per-request budgets are enforced:

- Maximum retries: `2` rewrite-and-retrieve cycles.
- Maximum model calls per request: `6` total LLM invocations.
- Maximum tokens per request: `4500` combined input and output tokens.
- Generation temperature: `0.0` with Pydantic-validated structured output containing `answer`, `citations`, and `enough_evidence`.

## Citation Verification and Abstention

After generation, every sentence carrying a numbered citation such as `[1]` or `[2]` is verified against the exact text of its cited passage. Unsupported claims are flagged or removed before finishing. If evidence grading scores below the minimum threshold (`0.22` normalized evidence score) after exhausting retries, the agent explicitly abstains rather than fabricating an answer.

## Version 2.0 Limits and Configuration

| Parameter | v2.0 Value | Change from v1.0 |
|---|---|---|
| Chunking strategy | Structure-aware 380 tokens | Preserves headings and tables |
| Overlap | 12% (within section) | Never crosses heading boundary |
| Retrieval mode | Hybrid (Dense+BM25) + RRF + Rerank | Added BM25, RRF, cross-encoder |
| Max retries per query | 2 | Added bounded retry loop |
| Max model calls | 6 per request | Prevents runaway cost |
| Generation temperature | 0.0 | Deterministic grounded answers |
| Citation verification | Claim-level entailment check | Flags unsupported citations |
| Abstention threshold | 0.22 evidence score | Tested on unanswerable set |
| Request timeout | 45 seconds | Covers multi-hop decomposition |
| Corpus capacity target | 1,000 pages (v1 scope) | Scales with Qdrant payload indexes |
| Error code prefix | `CRAG-200` | Structured error taxonomy |

## Error Codes in v2.0

- `CRAG-201`: Rate limit exceeded for client IP (HTTP 429).
- `CRAG-204`: Question exceeds maximum allowed length of 600 characters (HTTP 422).
- `CRAG-212`: Request token budget (4500 tokens) reached during agent retry loop.
- `CRAG-220`: Evidence grader triggered abstention because top passage score fell below threshold.
- `CRAG-231`: Citation verifier flagged one or more claims lacking supporting passage overlap.
