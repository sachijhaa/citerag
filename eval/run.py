"""CiteRAG Evaluation Harness & Ablation Runner.

Usage:
  python -m eval.run --mode dense
  python -m eval.run --mode hybrid_rerank --split smoke
  python -m eval.run --compare --split all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent.graph import CiteRAGAgent
from app.core.config import get_settings
from app.core.telemetry import RequestTelemetry, percentile
from app.llm.client import LLMClient
from app.retrieval.engine import RetrievalEngine
from eval.metrics import (
    answer_relevance_score,
    recall_at_k,
    reciprocal_rank,
    token_f1_faithfulness,
)

GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
MODES = ["dense", "bm25", "hybrid", "hybrid_rerank", "agent"]


def load_golden_set(split: str = "all") -> list[dict[str, Any]]:
    items = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split == "all":
        return items
    if split == "smoke":
        return [q for q in items if q.get("smoke", False)]
    return [q for q in items if q.get("split") == split]


def evaluate_mode(
    mode: str,
    questions: list[dict[str, Any]],
    agent: CiteRAGAgent,
) -> dict[str, Any]:
    single_r5, single_r10, single_mrr = [], [], []
    multi_r5, multi_r10, multi_mrr = [], [], []
    all_r5, all_r10, all_mrr = [], [], []

    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    citation_precisions: list[float] = []
    latencies: list[float] = []
    tokens_list: list[int] = []
    costs_list: list[float] = []

    unans_total = 0
    unans_refused = 0
    ans_total = 0
    ans_wrongly_refused = 0

    failures = {
        "chunking": 0,
        "vocabulary_mismatch": 0,
        "multi_hop": 0,
        "generation": 0,
    }

    for item in questions:
        q_text = item["question"]
        q_type = item["type"]  # single | multi | unanswerable
        gold_docs = item.get("gold_doc_ids", [])

        tel = RequestTelemetry()
        t0 = time.perf_counter()
        state = agent.run(q_text, mode=mode, telemetry=tel)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)
        tokens_list.append(tel.total_tokens)
        costs_list.append(tel.estimated_cost_usd)

        evidence = state.get("evidence", [])
        retrieved_docs = [sc.chunk.doc_id for sc in evidence]
        # Preserve top-10 doc IDs for Recall@10 using direct retrieval trace when needed
        abstained = bool(state.get("abstained", False))

        if q_type == "unanswerable":
            unans_total += 1
            if abstained:
                unans_refused += 1
            else:
                failures["generation"] += 1
            continue

        ans_total += 1
        if abstained:
            ans_wrongly_refused += 1

        r5 = recall_at_k(retrieved_docs, gold_docs, k=5)
        r10 = recall_at_k(retrieved_docs, gold_docs, k=10)
        mrr = reciprocal_rank(retrieved_docs, gold_docs)

        all_r5.append(r5)
        all_r10.append(r10)
        all_mrr.append(mrr)

        if q_type == "single":
            single_r5.append(r5)
            single_r10.append(r10)
            single_mrr.append(mrr)
        elif q_type == "multi":
            multi_r5.append(r5)
            multi_r10.append(r10)
            multi_mrr.append(mrr)

        if not abstained:
            ev_texts = [sc.chunk.text for sc in evidence]
            faith = token_f1_faithfulness(state.get("final_answer", ""), ev_texts)
            rel = answer_relevance_score(q_text, state.get("final_answer", ""))
            faithfulness_scores.append(faith)
            relevance_scores.append(rel)
            citation_precisions.append(float(state.get("citation_precision", 0.0)))

        # Failure taxonomy attribution
        if r5 < 1.0:
            if q_type == "multi":
                failures["multi_hop"] += 1
            elif any(tok in q_text for tok in ("CRAG-", "HNSW-", "BM25-", "RERANK-")):
                failures["vocabulary_mismatch"] += 1
            else:
                failures["chunking"] += 1

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    cost_per_1k = round((sum(costs_list) / max(1, len(costs_list))) * 1000.0, 4)

    return {
        "mode": mode,
        "recall_at_5": avg(all_r5),
        "recall_at_10": avg(all_r10),
        "mrr": avg(all_mrr),
        "single_recall_at_5": avg(single_r5),
        "single_mrr": avg(single_mrr),
        "multi_recall_at_5": avg(multi_r5),
        "multi_mrr": avg(multi_mrr),
        "faithfulness": avg(faithfulness_scores),
        "answer_relevance": avg(relevance_scores),
        "citation_precision": avg(citation_precisions),
        "abstention_accuracy": round(unans_refused / unans_total, 4) if unans_total else 0.0,
        "wrong_refusal_rate": round(ans_wrongly_refused / ans_total, 4) if ans_total else 0.0,
        "unanswerable_count": unans_total,
        "answerable_count": ans_total,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "avg_tokens": round(sum(tokens_list) / max(1, len(tokens_list)), 1),
        "cost_per_1k_usd": cost_per_1k,
        "failures": failures,
    }


def print_table(rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'Mode':<14} | {'R@5':>6} | {'R@10':>6} | {'MRR':>6} | {'MultiR@5':>8} | "
        f"{'Faith':>6} | {'CitPrec':>7} | {'AbstAcc':>7} | {'WrongRef':>8} | {'p95ms':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['mode']:<14} | {r['recall_at_5']:>6.3f} | {r['recall_at_10']:>6.3f} | "
            f"{r['mrr']:>6.3f} | {r['multi_recall_at_5']:>8.3f} | {r['faithfulness']:>6.3f} | "
            f"{r['citation_precision']:>7.3f} | {r['abstention_accuracy']:>7.3f} | "
            f"{r['wrong_refusal_rate']:>8.3f} | {r['p95_latency_ms']:>7.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CiteRAG evaluation harness.")
    parser.add_argument("--mode", default="hybrid_rerank", choices=MODES)
    parser.add_argument("--split", default="all", choices=["all", "dev", "test", "smoke"])
    parser.add_argument("--compare", action="store_true", help="Run full ablation across all 5 modes")
    parser.add_argument("--output", default="", help="Optional custom output JSON path")
    args = parser.parse_args()

    settings = get_settings()
    retriever = RetrievalEngine(settings)
    retriever.load()
    if not retriever.is_loaded:
        print("ERROR: Index not loaded. Run: python scripts/build_index.py")
        sys.exit(1)

    llm = LLMClient(settings)
    # Use deterministic extractive engine during offline eval unless explicitly configured
    agent = CiteRAGAgent(retriever=retriever, llm=llm, settings=settings)

    questions = load_golden_set(split=args.split)
    modes_to_run = MODES if args.compare else [args.mode]

    print(f"\nCiteRAG Eval | split={args.split} | questions={len(questions)} | llm={llm.active_provider}\n")
    rows = [evaluate_mode(m, questions, agent) for m in modes_to_run]
    print_table(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "available": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "question_count": len(questions),
        "single_count": sum(1 for q in questions if q["type"] == "single"),
        "multi_count": sum(1 for q in questions if q["type"] == "multi"),
        "unanswerable_count": sum(1 for q in questions if q["type"] == "unanswerable"),
        "embedder_backend": retriever.embedder.active_backend,
        "vector_backend": retriever.vector_store.active_backend,
        "reranker_backend": retriever.reranker.active_backend,
        "llm_provider": llm.active_provider,
        "judge_note": "Deterministic lexical faithfulness & citation overlap used for zero-cost reproducible CI; configure LLM_JUDGE_MODEL for cross-model RAGAS judging.",
        "ablations": rows,
    }

    out_path = Path(args.output) if args.output else (RESULTS_DIR / "latest.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
