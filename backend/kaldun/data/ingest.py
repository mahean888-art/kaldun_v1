"""Ingestion orchestrator: panel + news -> database + as-of tensor artifacts.

Source-agnostic: synthetic (sandbox) and live (production) paths emit identical
schemas, so everything downstream — encoder, model, attribution, editor — is
byte-for-byte the same code either way.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from sqlalchemy import delete, select

from kaldun.config import Settings
from kaldun.data.asof import AsOfTensor, build_asof_tensor, load_tensor, save_tensor
from kaldun.data.news.clustering import daily_bucket_embeddings, fit_buckets
from kaldun.data.panel.registry import REGISTRY
from kaldun.db import (
    BucketDay,
    NewsItem,
    PanelObservation,
    Series,
    init_db,
    session_scope,
    to_blob,
)
from kaldun.encoder.text import get_text_encoder


def ingest(settings: Settings) -> dict:
    """Full ingest: panel rows, articles, embeddings, buckets -> DB (+ artifacts)."""
    init_db()

    if settings.panel_source == "synthetic":
        from kaldun.data.news.synthetic import generate_news
        from kaldun.data.panel.synthetic import generate_world

        world = generate_world(settings)
        panel = world.panel
        articles = generate_news(settings, world)

        world.truth.to_parquet(settings.artifacts_dir / "truth.parquet")
        (settings.artifacts_dir / "events.json").write_text(
            json.dumps([{**asdict(e), "date": e.date.isoformat()} for e in world.events], indent=1)
        )
        (settings.artifacts_dir / "calendar.json").write_text(
            json.dumps(
                {
                    "fomc": [d.isoformat() for d in world.fomc_dates],
                    "opec": [d.isoformat() for d in world.quota_dates],
                },
                indent=1,
            )
        )
    else:
        from kaldun.data.news import live as news_live
        from kaldun.data.panel import live as panel_live

        panel = panel_live.fetch_all(settings)
        articles = news_live.fetch_all(settings)

    # --- embed + cluster news --------------------------------------------------
    encoder = get_text_encoder(settings)
    headlines = [a.headline for a in articles]
    emb = encoder.encode(headlines)
    bucket_model, bucket_ids = fit_buckets(settings, headlines, emb)
    np.savez(
        settings.artifacts_dir / "buckets.npz",
        centroids=bucket_model.centroids,
        names=np.array(bucket_model.bucket_names),
    )

    bucket_days = daily_bucket_embeddings(
        [a.published_at.date() for a in articles], bucket_ids, emb, [a.id for a in articles],
        settings.n_buckets,
    )

    # --- persist ------------------------------------------------------------------
    with session_scope() as s:
        for table in (PanelObservation, NewsItem, BucketDay, Series):
            s.execute(delete(table))
        for spec in REGISTRY:
            s.add(
                Series(
                    id=spec.id, name=spec.name, block=spec.block, unit=spec.unit,
                    freq=spec.freq, pub_lag_days=spec.pub_lag_days, description=spec.description,
                )
            )
        s.bulk_insert_mappings(
            PanelObservation,
            [
                {
                    "series_id": r.series_id, "obs_date": r.obs_date,
                    "published_at": r.published_at, "value": float(r.value),
                    "source": settings.panel_source,
                }
                for r in panel.itertuples()
            ],
        )
        s.bulk_insert_mappings(
            NewsItem,
            [
                {
                    "id": a.id, "published_at": a.published_at, "source": a.source,
                    "headline": a.headline, "snippet": a.snippet, "url": "",
                    "bucket_id": int(bucket_ids[i]), "bucket_truth": a.bucket_truth or None,
                    "event_id": a.event_id, "embedding": to_blob(emb[i]),
                    "synthetic": settings.news_source == "synthetic",
                }
                for i, a in enumerate(articles)
            ],
        )
        s.bulk_insert_mappings(
            BucketDay,
            [
                {
                    "date": d, "bucket_id": b, "embedding": to_blob(e),
                    "n_items": n, "top_item_ids": ids,
                }
                for (d, b), (e, n, ids) in bucket_days.items()
            ],
        )

    return {
        "panel_rows": int(len(panel)),
        "articles": len(articles),
        "buckets": bucket_model.bucket_names,
        "series": len(REGISTRY),
    }


def load_panel_from_db() -> pd.DataFrame:
    with session_scope() as s:
        rows = s.execute(
            select(
                PanelObservation.series_id, PanelObservation.obs_date,
                PanelObservation.published_at, PanelObservation.value,
            )
        ).all()
    return pd.DataFrame(rows, columns=["series_id", "obs_date", "published_at", "value"])


def load_bucket_days_from_db() -> tuple[dict, list[str]]:
    from kaldun.db.models import from_blob

    names = [str(x) for x in np.load(get_artifact_path("buckets.npz"))["names"]]
    with session_scope() as s:
        rows = s.execute(select(BucketDay)).scalars().all()
    days = {(r.date, r.bucket_id): (from_blob(r.embedding), r.n_items, r.top_item_ids) for r in rows}
    return days, names


def get_artifact_path(name: str):
    from kaldun.config import get_settings

    return get_settings().artifacts_dir / name


def build_tensor(settings: Settings) -> AsOfTensor:
    panel = load_panel_from_db()
    bucket_days, names = load_bucket_days_from_db()
    tensor = build_asof_tensor(
        panel=panel, bucket_days=bucket_days, bucket_names=names,
        world_start=settings.world_start, cutoff=settings.asof_date,
        train_end=settings.train_end, embed_dim=settings.embed_dim,
    )
    save_tensor(tensor, settings.artifacts_dir / "tensor.npz")
    return tensor


def load_tensor_artifact(settings: Settings) -> AsOfTensor:
    return load_tensor(settings.artifacts_dir / "tensor.npz")


def load_truth(settings: Settings) -> pd.DataFrame:
    return pd.read_parquet(settings.artifacts_dir / "truth.parquet")
