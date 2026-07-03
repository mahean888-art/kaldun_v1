"""SQLAlchemy models — one database holds the panel, news, states, questions, and the ledger.

Runs unchanged on SQLite (sandbox demo) and Postgres/Timescale (docker-compose).
Embeddings are stored as float32 bytes; on Postgres these columns can be migrated
to pgvector without touching call sites (see infra/postgres-init.sql).
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def to_blob(arr: np.ndarray) -> bytes:
    return np.asarray(arr, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class Series(Base):
    __tablename__ = "series"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    block: Mapped[str] = mapped_column(String(32))  # energy | macro | policy | market
    unit: Mapped[str] = mapped_column(String(32))
    freq: Mapped[str] = mapped_column(String(4))  # D | W | M
    pub_lag_days: Mapped[int] = mapped_column(Integer, default=0)
    description: Mapped[str] = mapped_column(Text, default="")


class PanelObservation(Base):
    """One value of one series, with both its reference date and its publication date.

    published_at is the as-of key: training and inference may only see rows with
    published_at <= cutoff (ALFRED-style vintage discipline).
    """

    __tablename__ = "panel_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    series_id: Mapped[str] = mapped_column(ForeignKey("series.id"), index=True)
    obs_date: Mapped[date] = mapped_column(Date)
    published_at: Mapped[date] = mapped_column(Date)
    value: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(32), default="synthetic")

    __table_args__ = (
        Index("ix_panel_series_obs", "series_id", "obs_date"),
        Index("ix_panel_series_pub", "series_id", "published_at"),
    )


class NewsItem(Base):
    __tablename__ = "news_items"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    published_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    source: Mapped[str] = mapped_column(String(80))
    headline: Mapped[str] = mapped_column(Text)
    snippet: Mapped[str] = mapped_column(Text, default="")
    url: Mapped[str] = mapped_column(Text, default="")
    bucket_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    bucket_truth: Mapped[str | None] = mapped_column(String(40), nullable=True)  # generator ground truth
    event_id: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    synthetic: Mapped[bool] = mapped_column(Boolean, default=True)


class BucketDay(Base):
    """Daily topic-bucket embedding: mean of the day's article embeddings per bucket."""

    __tablename__ = "bucket_days"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[date] = mapped_column(Date, index=True)
    bucket_id: Mapped[int] = mapped_column(Integer)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    n_items: Mapped[int] = mapped_column(Integer, default=0)
    top_item_ids: Mapped[list] = mapped_column(JSON, default=list)

    __table_args__ = (Index("ix_bucket_days_date_bucket", "date", "bucket_id", unique=True),)


class WorldState(Base):
    """z_t — the latent world state for one day under one model version."""

    __tablename__ = "world_states"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[date] = mapped_column(Date, index=True)
    model_version: Mapped[str] = mapped_column(String(40), index=True)
    z: Mapped[bytes] = mapped_column(LargeBinary)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)

    __table_args__ = (Index("ix_world_states_ver_date", "model_version", "date", unique=True),)


class Question(Base):
    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(32))  # Energy | Macro | Policy | Regime
    kind: Mapped[str] = mapped_column(String(16))  # threshold | path | free
    rule: Mapped[dict] = mapped_column(JSON)  # ResolutionRule payload
    horizon_date: Mapped[date] = mapped_column(Date)
    pinned: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default="open")  # open | resolved
    outcome: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    resolved_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    market_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    market_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Forecast(Base):
    """The ledger. Every probability the system ever shows is written here first."""

    __tablename__ = "forecasts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    state_date: Mapped[date] = mapped_column(Date)
    model_version: Mapped[str] = mapped_column(String(40))
    evidence_cutoff: Mapped[date] = mapped_column(Date)
    p_raw: Mapped[float] = mapped_column(Float)
    p_cal: Mapped[float] = mapped_column(Float)
    band_low: Mapped[float] = mapped_column(Float)
    band_high: Mapped[float] = mapped_column(Float)
    method: Mapped[str] = mapped_column(String(24))  # rollout_count | prop_head | blend
    timeline: Mapped[list | None] = mapped_column(JSON, nullable=True)
    scenario_id: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    resolved_outcome: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    brier: Mapped[float | None] = mapped_column(Float, nullable=True)


class Scenario(Base):
    """A counterfactual edit: synthetic evidence and/or numeric clamps, plus its results."""

    __tablename__ = "scenarios"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    text: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(16))  # evidence | clamp | mixed
    payload: Mapped[dict] = mapped_column(JSON)
    base_state_date: Mapped[date] = mapped_column(Date)
    model_version: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending | done | failed
    results: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(String(40), primary_key=True)
    trained_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    path: Mapped[str] = mapped_column(Text)
    deployed: Mapped[bool] = mapped_column(Boolean, default=False)
