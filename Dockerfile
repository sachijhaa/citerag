# Multi-stage production Dockerfile for CiteRAG API
# - Pre-builds indexes at build time (no ingestion delay on startup)
# - Runs as non-root user `citerag`

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

COPY pyproject.toml ./
RUN pip install --no-cache-dir --prefix=/install .

COPY app ./app
COPY data ./data
COPY eval ./eval
COPY scripts ./scripts

# Pre-compute chunks, normalized dense vectors, and BM25 index offline
RUN PYTHONPATH=/install/lib/python3.11/site-packages:. python scripts/ingest.py \
 && PYTHONPATH=/install/lib/python3.11/site-packages:. python scripts/build_index.py

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd -r citerag && useradd -r -g citerag -d /app -s /sbin/nologin citerag

WORKDIR /app

COPY --from=builder /install /usr/local
COPY --from=builder /build/app ./app
COPY --from=builder /build/data ./data
COPY --from=builder /build/eval ./eval
COPY --from=builder /build/scripts ./scripts

RUN chown -R citerag:citerag /app
USER citerag

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
