"""SQLAlchemy persistence for chat logs, feedback, and eval run history.

Uses SQLite locally (zero setup) and PostgreSQL via DATABASE_URL in Docker/production.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


class ChatLog(Base):
    __tablename__ = "chat_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    abstained: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class FeedbackEntry(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    answer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    rating: Mapped[str] = mapped_column(String(16), nullable=False)  # up | down
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


_engine = None
_SessionLocal: sessionmaker[Session] | None = None


def init_db() -> None:
    global _engine, _SessionLocal
    settings = get_settings()
    url = settings.database_url
    if url.startswith("sqlite:///"):
        db_path = Path(url.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(url, connect_args={"check_same_thread": False})
    else:
        _engine = create_engine(url)
    Base.metadata.create_all(bind=_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)


def get_session() -> Session | None:
    if _SessionLocal is None:
        return None
    return _SessionLocal()


def log_chat(
    answer_id: str,
    question: str,
    mode: str,
    answer: str,
    abstained: bool,
    latency_ms: float,
    total_tokens: int,
    estimated_cost_usd: float,
) -> None:
    session = get_session()
    if session is None:
        return
    try:
        entry = ChatLog(
            id=answer_id,
            question=question,
            mode=mode,
            answer=answer,
            abstained=1 if abstained else 0,
            latency_ms=latency_ms,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost_usd,
        )
        session.merge(entry)
        session.commit()
    finally:
        session.close()


def save_feedback(answer_id: str, rating: str, comment: str = "") -> dict[str, Any]:
    session = get_session()
    if session is None:
        return {"saved": False, "answer_id": answer_id, "rating": rating}
    try:
        fb = FeedbackEntry(answer_id=answer_id, rating=rating, comment=comment)
        session.add(fb)
        session.commit()
        return {"saved": True, "id": fb.id, "answer_id": answer_id, "rating": rating}
    finally:
        session.close()
