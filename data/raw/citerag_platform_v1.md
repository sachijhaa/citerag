# CiteRAG Platform Specification v1.0

Version: v1.0
Date: 2026-06-15
Source: https://docs.citerag.local/specs/v1
Status: Superseded by v2.0

## Overview

CiteRAG v1.0 was the initial single-stage question-answering prototype designed for internal engineering documentation. It relied exclusively on fixed-size character splitting and single-vector cosine similarity retrieval over a local vector store.

## Ingestion and Chunking Policy

In v1.0, documents were split using a fixed-size character window of 1000 characters with a 100-character overlap. Heading hierarchies were stripped during parsing, and Markdown tables were flattened into plain text lines without repeating headers. Re-ingestion re-embedded the entire corpus on every run because no content hash deduplication existed.

## Retrieval Architecture

CiteRAG v1.0 executed a single dense vector query returning the top 5 passages. There was no keyword search (BM25), no Reciprocal Rank Fusion (RRF), and no cross-encoder reranking stage. Exact identifiers such as error codes, HTTP statuses, and numeric SLA limits frequently dropped outside the top 5 results.

## Generation and Safety Controls

The v1.0 generator used temperature 0.7 with a generic system prompt and did not require structured citation outputs. It lacked a citation verification pass and had no formal abstention policy, meaning unanswerable questions routinely produced fluent hallucinations.

## Version 1.0 Limits and Benchmarks

| Parameter | v1.0 Value | Operational Note |
|---|---|---|
| Chunking strategy | Fixed 1000 chars | Often split tables mid-row |
| Overlap | 100 chars (10%) | No heading path prepended |
| Retrieval mode | Dense only | Top-5 cosine similarity |
| Max retries per query | 0 | Single-shot retrieval |
| Generation temperature | 0.7 | Higher creativity, lower grounding |
| Citation verification | None | Unchecked inline links |
| Abstention threshold | None | Always returned an answer |
| Request timeout | 30 seconds | Hard gateway cutoff |
| Corpus capacity target | 250 pages | Prototype scale |
| Error code prefix | `CRAG-100` | Legacy ingestion/search errors |

## Known Legacy Error Codes

- `CRAG-101`: Fixed chunker encountered an unreadable binary stream.
- `CRAG-104`: Dense vector dimension mismatch between encoder and collection.
- `CRAG-109`: Upstream LLM timeout exceeded the 30-second v1.0 cutoff.
