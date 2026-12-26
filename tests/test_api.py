"""Integration tests for FastAPI endpoints and SSE event sequence."""

from fastapi.testclient import TestClient

from app.api.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "chunk_count" in body


def test_documents_and_graph_endpoints():
    with TestClient(app) as client:
        docs_r = client.get("/api/documents")
        assert docs_r.status_code == 200
        assert "documents" in docs_r.json()

        graph_r = client.get("/api/graph")
        assert graph_r.status_code == 200
        g = graph_r.json()
        assert "nodes" in g and "edges" in g


def test_ask_sse_sequence():
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/api/ask",
            json={"question": "What does error code CRAG-212 signify?", "mode": "agent"},
        ) as resp:
            assert resp.status_code == 200
            raw = resp.read().decode("utf-8")
            assert "event: status" in raw
            assert "event: sources" in raw
            assert "event: token" in raw
            assert "event: trace" in raw
            assert "event: done" in raw
