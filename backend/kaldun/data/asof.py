"""As-of tensor builder — the strict evidence-cutoff discipline (spec §2.3).

For any grid day t, features use only rows with published_at <= t (ALFRED-style
vintages: a May CPI value does not exist for the model until mid-June). The truth
panel (obs_date-keyed) is used exclusively for grading resolutions, never as input.
Normalization stats are fit on the training window only and stored with the tensor.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from kaldun.data.panel.registry import REGISTRY

CAL_FEATURES = 7  # month sin/cos + day-of-week one-hot(5)


@dataclass
class AsOfTensor:
    dates: pd.DatetimeIndex  # business days, world_start..cutoff
    X: np.ndarray  # (T, F) z-scored features: [level x S | chg20 x S | calendar x 7]
    levels: np.ndarray  # (T, S) published levels, untransformed (display / clamps)
    bucket_emb: np.ndarray  # (T, K, E) daily bucket embeddings (zero when no news)
    bucket_n: np.ndarray  # (T, K) article counts
    series_ids: list[str]
    bucket_names: list[str]
    norm: dict  # per-channel {mean, std}; plus per-series transform
    cutoff: date

    @property
    def n_series(self) -> int:
        return len(self.series_ids)

    def index_of(self, d: date) -> int:
        loc = self.dates.searchsorted(pd.Timestamp(d), side="right") - 1
        if loc < 0:
            raise KeyError(f"{d} before tensor start")
        return int(loc)

    # -- feature <-> level mapping (used by rollout decoding and clamps) ------
    def level_to_feature(self, series_idx: int, level: float) -> float:
        sid = self.series_ids[series_idx]
        tr = self.norm["transform"][sid]
        v = np.log(max(level, 1e-6)) if tr == "log" else level
        m, s = self.norm["lvl_mean"][series_idx], self.norm["lvl_std"][series_idx]
        return (v - m) / s

    def feature_to_level(self, series_idx: int, feat: np.ndarray | float) -> np.ndarray | float:
        sid = self.series_ids[series_idx]
        m, s = self.norm["lvl_mean"][series_idx], self.norm["lvl_std"][series_idx]
        v = np.asarray(feat) * s + m
        if self.norm["transform"][sid] == "log":
            v = np.exp(np.clip(v, -20, 20))
        return v


def _published_series(panel: pd.DataFrame, sid: str, grid: pd.DatetimeIndex, cutoff: date) -> np.ndarray:
    """Last published value as of each grid day (vintage-correct forward fill)."""
    sub = panel[(panel.series_id == sid) & (panel.published_at <= cutoff)]
    sub = sub.sort_values(["published_at", "obs_date"])
    out = np.full(len(grid), np.nan)
    pubs = pd.DatetimeIndex(sub.published_at)
    pos = grid.searchsorted(pubs, side="left")  # first grid day the value is visible
    for p, v in zip(pos, sub.value.to_numpy(), strict=True):
        if p < len(grid):
            out[p:] = v  # later publications overwrite (vintages win by recency)
    # backfill the pre-first-publication stretch with the first known value
    if np.isnan(out[0]):
        valid = np.nonzero(~np.isnan(out))[0]
        if len(valid):
            out[: valid[0]] = out[valid[0]]
    return out


def build_asof_tensor(
    panel: pd.DataFrame,
    bucket_days: dict[tuple[date, int], tuple[np.ndarray, int, list[str]]],
    bucket_names: list[str],
    world_start: date,
    cutoff: date,
    train_end: date,
    embed_dim: int,
    norm: dict | None = None,
) -> AsOfTensor:
    grid = pd.bdate_range(world_start, cutoff)
    series_ids = [s.id for s in REGISTRY]
    S, T, K = len(series_ids), len(grid), len(bucket_names)

    levels = np.zeros((T, S), dtype=np.float64)
    trans = np.zeros((T, S), dtype=np.float64)
    transform = {s.id: s.transform for s in REGISTRY}
    for j, sid in enumerate(series_ids):
        lv = _published_series(panel, sid, grid, cutoff)
        levels[:, j] = lv
        trans[:, j] = np.log(np.clip(lv, 1e-6, None)) if transform[sid] == "log" else lv

    chg = trans - np.vstack([np.repeat(trans[:1], 20, axis=0), trans[:-20]])

    if norm is None:
        fit_mask = grid <= pd.Timestamp(train_end)
        lvl_mean = trans[fit_mask].mean(axis=0)
        lvl_std = np.maximum(trans[fit_mask].std(axis=0), 1e-6)
        chg_mean = chg[fit_mask].mean(axis=0)
        chg_std = np.maximum(chg[fit_mask].std(axis=0), 1e-6)
        norm = {
            "lvl_mean": lvl_mean, "lvl_std": lvl_std,
            "chg_mean": chg_mean, "chg_std": chg_std,
            "transform": transform,
        }
    else:
        norm = {**norm, "transform": transform}

    z_lvl = (trans - norm["lvl_mean"]) / norm["lvl_std"]
    z_chg = (chg - norm["chg_mean"]) / norm["chg_std"]

    month = grid.month.to_numpy()
    cal = np.zeros((T, CAL_FEATURES), dtype=np.float64)
    cal[:, 0] = np.sin(2 * np.pi * month / 12)
    cal[:, 1] = np.cos(2 * np.pi * month / 12)
    for k in range(5):
        cal[:, 2 + k] = (grid.weekday == k).astype(float)

    X = np.concatenate([z_lvl, z_chg, cal], axis=1).astype(np.float32)

    bucket_emb = np.zeros((T, K, embed_dim), dtype=np.float32)
    bucket_n = np.zeros((T, K), dtype=np.float32)
    date_pos = {d: i for i, d in enumerate(grid.date)}
    for (d, b), (emb, n, _ids) in bucket_days.items():
        i = date_pos.get(d)
        if i is not None and b < K and d <= cutoff:
            bucket_emb[i, b] = emb
            bucket_n[i, b] = float(n)

    return AsOfTensor(
        dates=grid, X=X, levels=levels, bucket_emb=bucket_emb, bucket_n=bucket_n,
        series_ids=series_ids, bucket_names=bucket_names, norm=norm, cutoff=cutoff,
    )


def save_tensor(t: AsOfTensor, path) -> None:
    np.savez_compressed(
        path,
        dates=t.dates.to_numpy().astype("datetime64[D]").astype(np.int64),
        X=t.X, levels=t.levels, bucket_emb=t.bucket_emb, bucket_n=t.bucket_n,
        series_ids=np.array(t.series_ids), bucket_names=np.array(t.bucket_names),
        lvl_mean=t.norm["lvl_mean"], lvl_std=t.norm["lvl_std"],
        chg_mean=t.norm["chg_mean"], chg_std=t.norm["chg_std"],
        cutoff=np.array([t.cutoff.toordinal()]),
    )


def load_tensor(path) -> AsOfTensor:
    z = np.load(path, allow_pickle=False)
    dates = pd.DatetimeIndex(z["dates"].astype("datetime64[D]"))
    series_ids = [str(s) for s in z["series_ids"]]
    transform = {s.id: s.transform for s in REGISTRY}
    return AsOfTensor(
        dates=dates, X=z["X"], levels=z["levels"], bucket_emb=z["bucket_emb"], bucket_n=z["bucket_n"],
        series_ids=series_ids, bucket_names=[str(b) for b in z["bucket_names"]],
        norm={
            "lvl_mean": z["lvl_mean"], "lvl_std": z["lvl_std"],
            "chg_mean": z["chg_mean"], "chg_std": z["chg_std"], "transform": transform,
        },
        cutoff=date.fromordinal(int(z["cutoff"][0])),
    )
