# Evaluation Harness & RAGAS Methodology Guide

Version: v1.2
Date: 2026-12-02
Source: https://docs.citerag.local/eval/methodology
Status: Active

## Golden Rule of Evaluation

Build the evaluation harness before adding fancy agentic features. A system judged by eyeballing three demo questions cannot tell whether a prompt edit, chunk size change, or reranker actually improved quality.

## Golden Set Composition and Anti-Leakage Split

The recommended golden set contains `60` to `100` human-verified questions divided by type:

- Single-fact answerable (~50–65%): facts, tables, numbers, and exact error codes inside one document.
- Multi-document / multi-hop (~15–25%): comparisons across versions or synthesizing facts from two separate documents.
- Unanswerable (~20–25%): plausible questions whose answers do not exist anywhere in the corpus, designed specifically to measure abstention.

To avoid overfitting, the golden set is split into a **dev set (~60%)** used for tuning chunk sizes, RRF constants, and thresholds, and a sealed **test set (~40%)** used strictly for final reported metrics. Tuning directly on the test set leaks performance and invalidates reported numbers.

## Metric Definitions

| Metric | Category | Formula / Interpretation | Target Signal |
|---|---|---|---|
| Recall@5 | Retrieval | Fraction of gold relevant chunks present in top-5 results | Higher is better (primary CI gate) |
| Recall@10 | Retrieval | Fraction of gold relevant chunks present in top-10 results | Higher is better |
| MRR | Retrieval | Mean of `1 / rank` of the first relevant gold chunk | Rewards pushing truth to rank 1 |
| Faithfulness | Answer Quality | Share of answer claims supported by the retrieved passages | Penalizes hallucination |
| Answer Relevance | Answer Quality | Alignment between the generated answer and the user question | Penalizes off-topic drift |
| Citation Precision | Grounding | Share of cited passages that genuinely support their claim | Audited via verification + spot check |
| Correct Refusal Rate | Abstention | Share of unanswerable questions properly refused | High refuses hallucinations |
| Wrong Refusal Rate | Abstention | Share of answerable questions incorrectly refused | Low avoids over-refusal |
| p50 / p95 Latency | Performance | Median and 95th-percentile end-to-end milliseconds | Measured per stage and total |

## Avoiding Judge Bias

When using an LLM-as-a-judge (such as RAGAS faithfulness scoring), the judge model should be a **different model** from the generator model, and this choice must be documented explicitly in the README. Using the same model for both generation and judging introduces self-preference bias. Automated scores should be complemented with a manual review of at least 20 answers.

## Continuous Integration (CI) Evaluation Gate

Every pull request executes a deterministic smoke evaluation over roughly 15 representative questions using cached or mocked LLM calls so CI remains free, fast, and repeatable. The CI gate compares the candidate run against `eval/baseline.json` committed in the repository.

- Default Recall@5 drop tolerance: `0.05` (5 percentage points).
- Default Faithfulness drop tolerance: `0.05` (5 percentage points).
- If either metric drops beyond tolerance, the GitHub Actions workflow exits with status code `1` and blocks merging.

## Failure Taxonomy

Every evaluation report classifies misses into one of four categories to guide engineering fixes:

1. **Chunking failure**: relevant text was split away from its header or table column context.
2. **Vocabulary mismatch**: dense embeddings missed an exact term, acronym, or code that BM25 retrieves.
3. **Multi-hop failure**: single retrieval pass missed the second document needed for comparison.
4. **Generation / grounding failure**: evidence was retrieved properly, but the answer misstated or over-claimed beyond the passage.
