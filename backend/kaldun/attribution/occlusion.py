"""Occlusion attribution (spec §1.4): re-encode the recent window with one
input removed → Δp. Candidates are news buckets, numeric panel blocks, and
individual high-impact articles. All re-runs share the baseline's random seed
(common random numbers), so Δp measures the input, not the dice.

Sign convention: Δp > 0 means the input is pushing the probability UP
(removing it lowered the forecast).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sqlalchemy import select

from kaldun.data.panel.registry import REGISTRY
from kaldun.db import BucketDay, NewsItem, from_blob, session_scope
from kaldun.engine import Engine
from kaldun.model.rollout import RolloutSpec, rollout
from kaldun.questions.schema import ResolutionRule, eval_on_paths


@dataclass
class Attribution:
    question_id: str
    p_base: float
    drivers: list[dict]  # bucket/block level, ranked by |Δp|
    events: list[dict]  # article level, chronological (the timeline nodes)


def _p_from(engine: Engine, rule: ResolutionRule, res) -> float:
    j = engine.sidx[rule.series_id]
    out = eval_on_paths(rule, engine.tensor.levels[:, j], engine.tensor.dates,
                        res.levels[rule.series_id], res.dates)
    return float((out.sum() + 1) / (len(out) + 2))


def _refilter_and_roll(engine: Engine, X, Bemb, Bn, t0: int, horizon: int, n_paths: int, seed: int):
    with torch.no_grad():
        z = engine.Z[t0].unsqueeze(0)
        for t in range(X.shape[0]):
            o = engine.model.fuse(X[t : t + 1], Bemb[t : t + 1], Bn[t : t + 1])
            z = engine.model.step(o, z)
    spec = RolloutSpec(horizon_bdays=horizon, n_paths=n_paths, seed=seed)
    return rollout(engine.model, engine.tensor, z[0], engine.current_idx, spec)


def attribute_question(engine: Engine, question_id: str, rule: ResolutionRule,
                       n_paths: int | None = None) -> Attribution:
    s = engine.settings
    n_paths = n_paths or s.n_paths_interactive
    W = s.occlusion_window_days
    t = engine.current_idx
    t0 = max(0, t - W)
    horizon = engine.board_horizon_bdays([rule])
    seed = s.seed * 1000 + t  # matches the board's CRN seed

    X = torch.from_numpy(engine.tensor.X[t0 + 1 : t + 1])
    Bemb = torch.from_numpy(engine.tensor.bucket_emb[t0 + 1 : t + 1])
    Bn = torch.from_numpy(engine.tensor.bucket_n[t0 + 1 : t + 1])

    base = _refilter_and_roll(engine, X, Bemb, Bn, t0, horizon, n_paths, seed)
    p_base = _p_from(engine, rule, base)

    drivers: list[dict] = []

    # --- news buckets ------------------------------------------------------
    active = [k for k in range(len(engine.tensor.bucket_names)) if float(Bn[:, k].sum()) > 0]
    for k in active:
        B2, N2 = Bemb.clone(), Bn.clone()
        B2[:, k] = 0
        N2[:, k] = 0
        p = _p_from(engine, rule, _refilter_and_roll(engine, X, B2, N2, t0, horizon, n_paths, seed))
        drivers.append(
            {"kind": "news_bucket", "key": engine.tensor.bucket_names[k], "bucket_id": k,
             "delta_p": round(p_base - p, 4), "n_items": int(Bn[:, k].sum())}
        )

    # --- numeric blocks --------------------------------------------------------
    S = engine.tensor.n_series
    for block in sorted({sp.block for sp in REGISTRY}):
        idxs = [engine.sidx[sp.id] for sp in REGISTRY if sp.block == block]
        X2 = X.clone()
        for j in idxs:  # hold the block at its window-start value: "this month didn't happen"
            X2[:, j] = float(engine.tensor.X[t0, j])
            X2[:, S + j] = 0.0
        p = _p_from(engine, rule, _refilter_and_roll(engine, X2, Bemb, Bn, t0, horizon, n_paths, seed))
        drivers.append({"kind": "panel_block", "key": block, "delta_p": round(p_base - p, 4)})

    drivers.sort(key=lambda d: -abs(d["delta_p"]))

    # --- individual articles from the top news buckets -------------------------------
    top_buckets = [d["bucket_id"] for d in drivers if d["kind"] == "news_bucket"][:2]
    events: list[dict] = []
    window_dates = [d for d in engine.tensor.dates[t0 + 1 : t + 1].date]
    with session_scope() as db:
        for k in top_buckets:
            rows = db.execute(
                select(BucketDay).where(BucketDay.bucket_id == k, BucketDay.date.in_(window_dates))
            ).scalars().all()
            day_pos = {d: i for i, d in enumerate(window_dates)}
            # strongest days first; a couple of articles each
            rows.sort(key=lambda r: -r.n_items)
            for r in rows[:4]:
                items = db.execute(
                    select(NewsItem).where(NewsItem.id.in_(r.top_item_ids[:2]))
                ).scalars().all()
                for it in items:
                    B2, N2 = Bemb.clone(), Bn.clone()
                    i = day_pos[r.date]
                    if r.n_items > 1 and it.embedding is not None:
                        emb = from_blob(r.embedding) * r.n_items - from_blob(it.embedding)
                        emb = emb / (np.linalg.norm(emb) + 1e-9)
                        B2[i, k] = torch.from_numpy(emb)
                        N2[i, k] = r.n_items - 1
                    else:
                        B2[i, k] = 0
                        N2[i, k] = 0
                    p = _p_from(engine, rule,
                                _refilter_and_roll(engine, X, B2, N2, t0, horizon, n_paths, seed))
                    events.append(
                        {
                            "article_id": it.id,
                            "date": it.published_at.date().isoformat(),
                            "headline": it.headline,
                            "source": it.source,
                            "bucket": engine.tensor.bucket_names[k],
                            "event_id": it.event_id,
                            "delta_p": round(p_base - p, 4),
                        }
                    )

    events.sort(key=lambda e: e["date"])
    return Attribution(question_id=question_id, p_base=round(p_base, 4),
                       drivers=drivers, events=events)
