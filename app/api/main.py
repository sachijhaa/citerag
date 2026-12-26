"""FastAPI application for CiteRAG with SSE streaming, source viewer, 3D graph, and eval dashboard."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app import __version__
from app.agent.graph import CiteRAGAgent
from app.api.rate_limit import SlidingWindowRateLimiter
from app.api.schemas import AskRequest, FeedbackRequest
from app.core.config import get_settings
from app.core.db import init_db, log_chat, save_feedback
from app.core.logging import get_logger
from app.core.telemetry import RequestTelemetry
from app.llm.client import LLMClient
from app.retrieval.engine import RetrievalEngine

logger = get_logger(__name__)
settings = get_settings()

# Singletons loaded once at startup (never per-request!)
retriever = RetrievalEngine(settings)
llm_client = LLMClient(settings)
agent = CiteRAGAgent(retriever=retriever, llm=llm_client, settings=settings)
rate_limiter = SlidingWindowRateLimiter(max_requests=settings.rate_limit_per_minute, window_seconds=60)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting CiteRAG v%s ...", __version__)
    init_db()
    retriever.load()
    yield
    logger.info("Shutting down CiteRAG.")


app = FastAPI(
    title="CiteRAG API",
    description="Agentic Knowledge Copilot with Hybrid Retrieval, Citation Verification, Abstention, and Evaluation Harness",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "index_loaded": retriever.is_loaded,
        "chunk_count": len(retriever.chunks),
        "document_count": len(retriever.documents),
        "vector_backend": retriever.vector_store.active_backend,
        "embedder_backend": retriever.embedder.active_backend,
        "reranker_backend": retriever.reranker.active_backend,
        "llm_provider": llm_client.active_provider,
    }


@app.get("/api/documents")
async def list_documents() -> dict[str, Any]:
    return {
        "documents": [d.to_dict() for d in retriever.documents],
        "total_chunks": len(retriever.chunks),
    }


@app.get("/api/chunks/{chunk_id}")
async def get_chunk(chunk_id: str) -> dict[str, Any]:
    data = retriever.get_chunk_with_neighbors(chunk_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Chunk '{chunk_id}' not found")
    return data


@app.get("/api/graph")
async def get_knowledge_graph() -> dict[str, Any]:
    return retriever.build_3d_knowledge_graph()


@app.post("/api/feedback")
async def submit_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    result = save_feedback(payload.answer_id, payload.rating, payload.comment)
    return result


@app.get("/api/eval/latest")
async def get_latest_eval() -> dict[str, Any]:
    results_dir = Path("eval/results")
    latest_path = results_dir / "latest.json"
    if not latest_path.exists():
        return {
            "available": False,
            "message": "No evaluation results yet. Run: python -m eval.run --compare",
            "ablations": [],
        }
    return json.loads(latest_path.read_text(encoding="utf-8"))


@app.post("/api/ask")
async def ask_sse(request: Request, payload: AskRequest):
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.allow(client_ip):
        return JSONResponse(
            status_code=429,
            content={"code": "CRAG-201", "detail": "Rate limit exceeded (30 requests/minute)."},
        )

    if len(payload.question.strip()) > settings.max_question_chars:
        return JSONResponse(
            status_code=422,
            content={"code": "CRAG-204", "detail": f"Question exceeds {settings.max_question_chars} characters."},
        )

    answer_id = f"ans-{uuid.uuid4().hex[:12]}"

    async def event_stream() -> AsyncGenerator[str, None]:
        telemetry = RequestTelemetry()
        try:
            yield _sse("status", {"stage": "routing", "message": "Analyzing query intent and scope..."})
            await asyncio.sleep(0.01)

            yield _sse(
                "status",
                {
                    "stage": "retrieving",
                    "message": f"Running {payload.mode} retrieval pipeline...",
                },
            )

            # Execute agent in worker thread so FastAPI event loop stays responsive
            state = await asyncio.to_thread(
                agent.run,
                payload.question,
                payload.mode,
                payload.doc_ids,
                payload.version,
                telemetry,
            )

            evidence = state.get("evidence", [])
            sources_payload = [
                sc.to_source_dict(citation_index=i)
                for i, sc in enumerate(evidence, start=1)
            ]
            yield _sse(
                "sources",
                {
                    "answer_id": answer_id,
                    "sources": sources_payload,
                    "abstained": bool(state.get("abstained", False)),
                    "error_code": state.get("error_code"),
                },
            )

            if state.get("abstained"):
                yield _sse("status", {"stage": "abstaining", "message": "Evidence insufficient — abstaining safely."})
            else:
                yield _sse("status", {"stage": "generating", "message": "Streaming grounded cited answer..."})

            answer_text = state.get("final_answer", "")
            # Stream smoothly in small token groups for responsive TTFT
            words = answer_text.split(" ")
            chunk_size = 3
            for i in range(0, len(words), chunk_size):
                piece = " ".join(words[i : i + chunk_size])
                if i + chunk_size < len(words):
                    piece += " "
                yield _sse("token", {"text": piece})
                await asyncio.sleep(0.012)

            yield _sse("status", {"stage": "verifying", "message": "Citation verification complete."})

            trace_payload = {
                "answer_id": answer_id,
                "mode": payload.mode,
                "route": state.get("route"),
                "route_reason": state.get("route_reason"),
                "rewritten_queries": state.get("rewritten_queries", []),
                "is_multi_part": state.get("is_multi_part", False),
                "attempts": state.get("attempts", 1),
                "grade_decision": state.get("grade_decision"),
                "grade_reason": state.get("grade_reason"),
                "top_evidence_score": state.get("top_evidence_score", 0.0),
                "retrieval": state.get("retrieval_trace", {}),
                "steps": state.get("trace", []),
                "verification": state.get("verification_results", []),
                "citation_precision": state.get("citation_precision", 0.0),
                "abstained": bool(state.get("abstained", False)),
                "error_code": state.get("error_code"),
                "telemetry": telemetry.to_dict(),
            }
            yield _sse("trace", trace_payload)

            log_chat(
                answer_id=answer_id,
                question=payload.question,
                mode=payload.mode,
                answer=answer_text,
                abstained=bool(state.get("abstained", False)),
                latency_ms=telemetry.total_latency_ms,
                total_tokens=telemetry.total_tokens,
                estimated_cost_usd=telemetry.estimated_cost_usd,
            )

            yield _sse(
                "done",
                {
                    "answer_id": answer_id,
                    "abstained": bool(state.get("abstained", False)),
                    "error_code": state.get("error_code"),
                    "citation_precision": state.get("citation_precision", 0.0),
                    "total_latency_ms": telemetry.total_latency_ms,
                },
            )
        except Exception as exc:
            logger.exception("Error while streaming /api/ask")
            yield _sse("error", {"code": "CRAG-500", "message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
