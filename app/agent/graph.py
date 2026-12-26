"""Explicit LangGraph-compatible agentic state machine for CiteRAG.

Nodes:
  1. route             - Decide if question is in-scope and answerable from corpus
  2. rewrite_decompose - Rewrite query or decompose multi-part/comparison questions
  3. retrieve_fuse     - Execute dense / bm25 / hybrid / hybrid_rerank retrieval
  4. grade             - Score top evidence; generate, retry rewrite (<=2), or abstain
  5. generate          - Generate cited grounded answer (temperature 0)
  6. verify            - Verify every cited sentence against its source passage
  7. finish            - Finalize answer, citations, abstention flag, and trace
"""

from __future__ import annotations

import re
import time
from typing import Any

from app.agent.prompts import SYSTEM_GROUNDED_ANSWER, SYSTEM_QUERY_REWRITE
from app.agent.state import AgentState
from app.agent.verifier import parse_citations, verify_citations
from app.core.config import Settings, get_settings
from app.core.telemetry import RequestTelemetry
from app.llm.client import LLMClient
from app.retrieval.embedder import tokenize_text
from app.retrieval.engine import RetrievalEngine
from app.retrieval.types import ScoredChunk

_COMPARE_PATTERNS = re.compile(
    r"\b(compare|versus|vs\.?|difference between|changed from|upgrade from|both|and also|as well as)\b",
    re.I,
)
_OUT_OF_SCOPE_PATTERNS = re.compile(
    r"\b(weather|stock price|recipe|horoscope|celebrity|football match|movie plot|president of)\b",
    re.I,
)


def decompose_question(question: str) -> tuple[list[str], bool]:
    """Deterministically decompose multi-part or version-comparison questions into 1-3 queries."""
    q = question.strip()
    is_multi = bool(_COMPARE_PATTERNS.search(q))
    queries: list[str] = [q]

    # Version comparison: e.g. "Compare v1.0 and v2.0 ..."
    if re.search(r"\bv1(?:\.0)?\b", q, re.I) and re.search(r"\bv2(?:\.0)?\b", q, re.I):
        base = re.sub(r"\b(compare|difference between|versus|vs\.?|and)\b", " ", q, flags=re.I)
        base_clean = " ".join(base.split())
        q1 = re.sub(r"\bv2(?:\.0)?\b", "", base_clean, flags=re.I).strip()
        q2 = re.sub(r"\bv1(?:\.0)?\b", "", base_clean, flags=re.I).strip()
        queries = [q1, q2]
        return [x for x in queries if len(x) >= 6][:3], True

    # Two-clause "X and Y" / semicolon / multiple question marks
    parts = [p.strip(" ?.") for p in re.split(r"\?+|\s*;\s*|\band also\b", q) if p.strip(" ?.")]
    if len(parts) >= 2:
        return parts[:3], True

    if is_multi and " and " in q.lower():
        halves = [h.strip(" ?.") for h in re.split(r"\band\b", q, maxsplit=1, flags=re.I) if len(h.strip()) > 10]
        if len(halves) == 2:
            return [q, halves[0], halves[1]], True

    return queries, is_multi


def _rewrite_for_retry(question: str, attempt: int) -> list[str]:
    """Generate a broadened / keyword-focused rewrite query on retry."""
    tokens = [
        t
        for t in tokenize_text(question)
        if len(t) > 2
        and t
        not in {
            "what", "how", "why", "when", "where", "which", "does", "the", "for", "with",
            "from", "about", "tell", "give", "explain", "into", "between", "that", "this",
        }
    ]
    if attempt == 1:
        # Focus on top distinct keywords (helps BM25 & exact codes)
        return [" ".join(dict.fromkeys(tokens[:10])) or question]
    # Attempt 2: include shorter bigram core
    return [" ".join(dict.fromkeys(tokens[:6])) or question]


class CiteRAGAgent:
    """Orchestrates retrieval, grading, retry loops, grounded generation, and verification."""

    def __init__(
        self,
        retriever: RetrievalEngine,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)

    def run(
        self,
        question: str,
        mode: str = "agent",
        doc_ids: list[str] | None = None,
        version: str | None = None,
        telemetry: RequestTelemetry | None = None,
    ) -> AgentState:
        """Run the full pipeline synchronously and return complete typed AgentState."""
        tel = telemetry or RequestTelemetry()
        state: AgentState = {
            "question": question.strip(),
            "mode": mode,
            "doc_ids": doc_ids,
            "version": version,
            "attempts": 0,
            "trace": [],
            "model_calls": 0,
            "total_tokens": 0,
            "abstained": False,
            "error_code": None,
            "cited_indices": [],
            "verification_results": [],
            "citation_precision": 0.0,
        }

        # 1. ROUTE
        t0 = time.perf_counter()
        if mode == "agent" and _OUT_OF_SCOPE_PATTERNS.search(question):
            state["route"] = "decline"
            state["route_reason"] = "Question appears outside the indexed technical documentation domain."
            state["abstained"] = True
            state["error_code"] = "CRAG-220"
            state["final_answer"] = (
                "I cannot answer this from the indexed corpus because it falls outside the scope of "
                "CiteRAG's technical documentation (CRAG-220)."
            )
            state["evidence"] = []
            state["retrieval_trace"] = {"mode": mode, "queries": [question], "routed": "decline"}
            dur = (time.perf_counter() - t0) * 1000.0
            tel.record_stage("route", dur, state["route_reason"])
            state["trace"].append({"step": "route", "duration_ms": round(dur, 2), "decision": "decline", "reason": state["route_reason"]})
            return state

        state["route"] = "answerable"
        state["route_reason"] = "In-scope technical knowledge query."
        dur = (time.perf_counter() - t0) * 1000.0
        tel.record_stage("route", dur, state["route_reason"])
        state["trace"].append({"step": "route", "duration_ms": round(dur, 2), "decision": "proceed"})

        # 2. REWRITE / DECOMPOSE
        t0 = time.perf_counter()
        if mode == "agent":
            queries, is_multi = decompose_question(question)
            # Optionally refine with hosted LLM if configured and budget allows
            if (
                self.llm.active_provider != "extractive"
                and not is_multi
                and state["model_calls"] < self.settings.agent_max_model_calls
            ):
                rw = self.llm.generate_text(
                    f"Question: {question}",
                    system=SYSTEM_QUERY_REWRITE,
                    temperature=0.0,
                    max_tokens=120,
                )
                if rw.text:
                    lines = [ln.strip("- •").strip() for ln in rw.text.splitlines() if ln.strip()]
                    if lines:
                        queries = lines[:3]
                    tel.add_llm_usage(rw.input_tokens, rw.output_tokens, rw.provider, rw.cached)
                    state["model_calls"] += 0 if rw.cached else 1
                    state["total_tokens"] += rw.input_tokens + rw.output_tokens
            state["rewritten_queries"] = queries
            state["is_multi_part"] = is_multi
        else:
            state["rewritten_queries"] = [question]
            state["is_multi_part"] = False

        dur = (time.perf_counter() - t0) * 1000.0
        tel.record_stage("rewrite_decompose", dur, f"{len(state['rewritten_queries'])} queries")
        state["trace"].append(
            {
                "step": "rewrite_decompose",
                "duration_ms": round(dur, 2),
                "queries": state["rewritten_queries"],
                "multi_part": state["is_multi_part"],
            }
        )

        # 3 & 4. RETRIEVE + FUSE/RERANK + GRADE LOOP (bounded to max_retries)
        max_attempts = (self.settings.agent_max_retries + 1) if mode == "agent" else 1
        evidence: list[ScoredChunk] = []
        retrieval_trace: dict[str, Any] = {}
        active_queries = list(state["rewritten_queries"])
        top_score = 0.0

        for attempt in range(max_attempts):
            state["attempts"] = attempt + 1
            t_ret = time.perf_counter()
            evidence, retrieval_trace = self.retriever.retrieve(
                queries=active_queries,
                mode=mode,
                top_k=self.settings.rerank_top_k,
                doc_ids=doc_ids,
                version=version,
            )
            dur_ret = (time.perf_counter() - t_ret) * 1000.0
            tel.record_stage(f"retrieve_attempt_{attempt + 1}", dur_ret, f"{len(evidence)} passages")

            top_score = max((c.score for c in evidence), default=0.0)
            state["evidence"] = evidence
            state["top_evidence_score"] = round(top_score, 4)
            state["retrieval_trace"] = retrieval_trace
            state["trace"].append(
                {
                    "step": "retrieve_fuse_rerank",
                    "attempt": attempt + 1,
                    "duration_ms": round(dur_ret, 2),
                    "queries": active_queries,
                    "returned": len(evidence),
                    "top_score": round(top_score, 4),
                }
            )

            # Grade evidence (fast threshold check on normalized score for rerank/agent modes)
            t_g = time.perf_counter()
            if mode == "agent":
                # Also verify raw lexical relevance for abstention accuracy
                has_lexical_anchor = self._has_evidence_anchor(question, evidence)
                enough = (
                    len(evidence) >= self.settings.evidence_min_passages
                    and top_score >= self.settings.evidence_min_score
                    and has_lexical_anchor
                )
                if enough:
                    state["grade_decision"] = "generate"
                    state["grade_reason"] = (
                        f"Sufficient evidence (top_score={top_score:.3f} >= {self.settings.evidence_min_score}, "
                        f"passages={len(evidence)})."
                    )
                    tel.record_stage("grade", (time.perf_counter() - t_g) * 1000.0, state["grade_reason"])
                    state["trace"].append({"step": "grade", "attempt": attempt + 1, "decision": "generate", "reason": state["grade_reason"]})
                    break
                elif attempt + 1 < max_attempts:
                    state["grade_decision"] = "rewrite"
                    state["grade_reason"] = f"Low evidence score ({top_score:.3f}); retrying with focused keyword rewrite."
                    active_queries = _rewrite_for_retry(question, attempt + 1)
                    tel.record_stage("grade", (time.perf_counter() - t_g) * 1000.0, state["grade_reason"])
                    state["trace"].append({"step": "grade", "attempt": attempt + 1, "decision": "rewrite", "next_queries": active_queries, "reason": state["grade_reason"]})
                else:
                    state["grade_decision"] = "abstain"
                    state["grade_reason"] = (
                        f"Evidence remained below threshold after {attempt + 1} attempts "
                        f"(top_score={top_score:.3f} < {self.settings.evidence_min_score} or weak lexical overlap)."
                    )
                    tel.record_stage("grade", (time.perf_counter() - t_g) * 1000.0, state["grade_reason"])
                    state["trace"].append({"step": "grade", "attempt": attempt + 1, "decision": "abstain", "reason": state["grade_reason"]})
            else:
                state["grade_decision"] = "generate"
                state["grade_reason"] = f"Direct mode ({mode}); skipping agent retry loop."
                tel.record_stage("grade", (time.perf_counter() - t_g) * 1000.0, state["grade_reason"])
                break

        # Handle abstention cleanly
        if state.get("grade_decision") == "abstain" or not evidence:
            state["abstained"] = True
            state["error_code"] = "CRAG-220"
            state["final_answer"] = (
                "I cannot answer this question with sufficient confidence because the indexed documents "
                "do not contain enough supporting evidence (CRAG-220). Try rephrasing with terms from "
                "the loaded corpus or switching documents."
            )
            state["verification_results"] = []
            state["citation_precision"] = 0.0
            state["cited_indices"] = []
            return state

        # Budget guard check
        if state["total_tokens"] >= self.settings.agent_max_tokens_per_request:
            state["abstained"] = True
            state["error_code"] = "CRAG-212"
            state["final_answer"] = "Request token budget reached before final generation (CRAG-212)."
            return state

        # 5. GENERATE
        t_gen = time.perf_counter()
        llm_resp = self.llm.generate_cited_answer(
            question=question,
            passages=evidence,
            system_prompt=SYSTEM_GROUNDED_ANSWER,
        )
        dur_gen = (time.perf_counter() - t_gen) * 1000.0
        tel.add_llm_usage(llm_resp.input_tokens, llm_resp.output_tokens, llm_resp.provider, llm_resp.cached)
        tel.record_stage("generate", dur_gen, f"provider={llm_resp.provider}, cached={llm_resp.cached}")
        state["model_calls"] += 0 if llm_resp.cached else 1
        state["total_tokens"] += llm_resp.input_tokens + llm_resp.output_tokens

        if not llm_resp.enough_evidence:
            state["abstained"] = True
            state["error_code"] = "CRAG-220"
            state["final_answer"] = llm_resp.text
            state["trace"].append({"step": "generate", "duration_ms": round(dur_gen, 2), "decision": "abstain"})
            return state

        state["draft_answer"] = llm_resp.text
        state["cited_indices"] = llm_resp.citations if llm_resp.citations is not None else parse_citations(llm_resp.text)
        state["trace"].append(
            {
                "step": "generate",
                "duration_ms": round(dur_gen, 2),
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "citations": state["cited_indices"],
            }
        )

        # 6. VERIFY CITATIONS
        t_ver = time.perf_counter()
        ver_results, cit_precision = verify_citations(llm_resp.text, evidence, support_threshold=0.22)
        dur_ver = (time.perf_counter() - t_ver) * 1000.0
        tel.record_stage("verify", dur_ver, f"precision={cit_precision:.2f}")
        state["verification_results"] = ver_results
        state["citation_precision"] = cit_precision
        if any(not r["supported"] for r in ver_results):
            state["error_code"] = "CRAG-231"
        state["trace"].append(
            {
                "step": "verify",
                "duration_ms": round(dur_ver, 2),
                "checked": len(ver_results),
                "citation_precision": cit_precision,
                "flagged": sum(1 for r in ver_results if not r["supported"]),
            }
        )

        # 7. FINISH
        state["final_answer"] = llm_resp.text
        state["abstained"] = False
        return state

    @staticmethod
    def _has_evidence_anchor(question: str, evidence: list[ScoredChunk]) -> bool:
        """Ensure unanswerable questions with zero shared domain terms trigger abstention reliably."""
        if not evidence:
            return False
        stops = {
            "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in", "for",
            "on", "with", "at", "by", "from", "as", "what", "how", "why", "when", "where", "which",
            "does", "do", "did", "can", "could", "should", "would", "be", "been", "it", "that", "this",
            "default", "maximum", "minimum", "value", "use", "used", "using", "many", "much", "number",
            "list", "give", "tell", "explain", "describe", "name", "type", "between", "compare",
            "difference", "version", "policy", "guide", "system", "citerag", "service", "model",
        }
        q_terms = {t for t in tokenize_text(question) if t not in stops and len(t) > 2}
        if not q_terms:
            return True

        best_overlap = 0.0
        for sc in evidence[:3]:
            p_terms = set(
                tokenize_text(f"{sc.chunk.title} {sc.chunk.version} {sc.chunk.heading_path} {sc.chunk.text}")
            )
            ov = len(q_terms & p_terms) / len(q_terms)
            if ov > best_overlap:
                best_overlap = ov

        # Require at least 40% key content term presence in a top-3 passage
        return best_overlap >= 0.40
