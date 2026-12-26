"""Central typed configuration for CiteRAG."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_env: str = "development"
    app_debug: bool = False
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    max_question_chars: int = 600
    rate_limit_per_minute: int = 30
    daily_budget_cap: int = 5000

    # Paths
    data_dir: Path = Path("data")
    raw_docs_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    database_url: str = "sqlite:///data/citerag.db"

    # Qdrant (optional; falls back cleanly to local numpy cosine store)
    qdrant_enabled: bool = False
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "citerag_chunks"

    # Retrieval & Chunking
    embedding_backend: Literal["auto", "sentence_transformers", "local_tfidf"] = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_backend: Literal["auto", "cross_encoder", "lightweight"] = "auto"
    reranker_model: str = "BAAI/bge-reranker-base"
    chunk_target_tokens: int = 380
    chunk_overlap_ratio: float = 0.12
    dense_top_k: int = 30
    bm25_top_k: int = 30
    rrf_k: int = 60
    rerank_candidates: int = 30
    rerank_top_k: int = 6

    # Agent Budgets
    agent_max_retries: int = 2
    agent_max_model_calls: int = 6
    agent_max_tokens_per_request: int = 4500
    evidence_min_score: float = 0.22
    evidence_min_passages: int = 1

    # LLM
    llm_provider: Literal["auto", "gemini", "groq", "ollama", "extractive"] = "auto"
    llm_model: str = "gemini-2.0-flash"
    llm_judge_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str = ""
    groq_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    llm_cache_dir: Path = Path("data/llm_cache")
    llm_cache_enabled: bool = True

    # Observability
    langchain_tracing_v2: bool = False
    langchain_project: str = "citerag-dev"
    langchain_api_key: str = ""

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
