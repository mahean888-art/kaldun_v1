"""Batched stochastic rollouts (spec §1.3) with three conditioning modes:

  free      — decode x̂ ~ N(μ(z), σ(z)), re-fuse with no news, step. N paths batched.
  injected  — synthetic evidence (from the counterfactual editor) enters the bucket
              slots at scheduled future steps — the same evidence pathway as real news.
  clamped   — a panel variable's future path is pinned; the clamp propagates through
              re-fusion into the state, so everything downstream moves with it.

Common random numbers: a fixed seed reproduces the exact noise sequence, so the
difference between a baseline and an edited/masked run is signal, not sampling error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from kaldun.data.asof import AsOfTensor
from kaldun.model.core import WorldModel, calendar_features


@dataclass
class Injection:
    bucket_id: int
    embedding: np.ndarray  # (E,) unit-normalized synthetic evidence embedding
    count: float  # article-count equivalent (edit strength)
    start_offset: int = 1  # business-day offsets into the future, inclusive
    end_offset: int = 10


@dataclass
class Clamp:
    series_id: str
    value: float  # level units (e.g. Brent at 100 $/bbl)
    start_offset: int = 1
    end_offset: int = 10_000  # effectively "until horizon"


@dataclass
class RolloutResult:
    dates: pd.DatetimeIndex  # future business days, length H
    levels: dict[str, np.ndarray]  # series_id -> (P, H) decoded levels
    z_last: torch.Tensor  # (P, z_dim)

    def quantiles(self, series_id: str, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict[str, list[float]]:
        arr = self.levels[series_id]
        return {f"q{int(q * 100):02d}": np.quantile(arr, q, axis=0).tolist() for q in qs}


@dataclass
class RolloutSpec:
    horizon_bdays: int
    n_paths: int
    seed: int
    injections: list[Injection] = field(default_factory=list)
    clamps: list[Clamp] = field(default_factory=list)


@torch.no_grad()
def rollout(model: WorldModel, tensor: AsOfTensor, z0: torch.Tensor, start_idx: int,
            spec: RolloutSpec) -> RolloutResult:
    d = model.dims
    P, H = spec.n_paths, spec.horizon_bdays
    S = d.n_series
    start_day = tensor.dates[start_idx]
    future = pd.bdate_range(start_day + pd.Timedelta(days=1), periods=H)
    cal = torch.from_numpy(calendar_features(future))

    lvl_mean = torch.from_numpy(np.asarray(tensor.norm["lvl_mean"], dtype=np.float32))
    lvl_std = torch.from_numpy(np.asarray(tensor.norm["lvl_std"], dtype=np.float32))
    log_mask = torch.tensor(
        [tensor.norm["transform"][s] == "log" for s in tensor.series_ids], dtype=torch.bool
    )
    sidx = {s: i for i, s in enumerate(tensor.series_ids)}

    clamp_feats = [
        (sidx[c.series_id], tensor.level_to_feature(sidx[c.series_id], c.value), c.start_offset, c.end_offset)
        for c in spec.clamps
    ]
    inj_emb = [
        (inj.bucket_id, torch.from_numpy(inj.embedding.astype(np.float32)), inj.count,
         inj.start_offset, inj.end_offset)
        for inj in spec.injections
    ]

    gen = torch.Generator().manual_seed(spec.seed)
    z = z0.reshape(1, -1).repeat(P, 1)
    levels = torch.zeros(P, H, S)

    for h in range(H):
        off = h + 1
        mu, sigma = model.obs_params(z)
        eps = torch.randn(P, d.f_num, generator=gen)
        xf = mu + sigma * eps
        for j, feat, o0, o1 in clamp_feats:
            if o0 <= off <= o1:
                xf[:, j] = feat  # level channel
                xf[:, S + j] = 0.0  # neutral 20d-change channel under a pin

        lv = xf[:, :S] * lvl_std + lvl_mean
        lv = torch.where(log_mask, torch.exp(torch.clamp(lv, -20, 20)), lv)
        levels[:, h, :] = lv

        b_emb = torch.zeros(P, d.n_buckets, d.embed_dim)
        b_n = torch.zeros(P, d.n_buckets)
        for b, emb, cnt, o0, o1 in inj_emb:
            if o0 <= off <= o1:
                b_emb[:, b] = emb
                b_n[:, b] = cnt

        x_full = torch.cat([xf, cal[h].expand(P, -1)], dim=-1)
        o = model.fuse(x_full, b_emb, b_n)
        z = model.step(o, z)

    return RolloutResult(
        dates=future,
        levels={s: levels[:, :, j].numpy() for s, j in sidx.items()},
        z_last=z,
    )
