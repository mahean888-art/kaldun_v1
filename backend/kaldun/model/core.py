"""The world model (spec §1.1–1.3), exactly:

  fuse:   [numeric features ‖ projected bucket embeddings ‖ bucket counts] → MLP → o_t
  state:  z_t = GRU(z_{t-1}, o_t)                       (the latent world state)
  dynamics: rollouts re-use the same GRU cell closed-loop — decode x̂ ~ N(μ(z), σ(z)),
            re-fuse (with no news, or with *injected* synthetic evidence), step.
  heads:  observation head (μ, σ over next-day panel features, Gaussian NLL)
          proposition head ((z, question embedding, horizon) → probability)

~3·10⁵ parameters. Bucket dropout during filtering doubles as training-time
occlusion, so masked-news inputs (attribution) and no-news rollouts are
in-distribution by construction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

CAL_FEATURES = 7


@dataclass
class ModelDims:
    n_series: int
    n_buckets: int
    embed_dim: int
    bucket_proj: int = 48
    obs_dim: int = 128
    z_dim: int = 128
    hidden: int = 256
    q_proj: int = 32

    @property
    def f_num(self) -> int:  # predicted numeric features: level + 20d-change per series
        return 2 * self.n_series

    @property
    def f_x(self) -> int:  # model input per day
        return self.f_num + CAL_FEATURES


class WorldModel(nn.Module):
    def __init__(self, dims: ModelDims):
        super().__init__()
        self.dims = dims
        d = dims
        self.bucket_proj = nn.Linear(d.embed_dim, d.bucket_proj)
        fusion_in = d.f_x + d.n_buckets * d.bucket_proj + d.n_buckets
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, d.hidden), nn.GELU(),
            nn.Linear(d.hidden, d.obs_dim), nn.LayerNorm(d.obs_dim),
        )
        self.cell = nn.GRUCell(d.obs_dim, d.z_dim)
        self.obs_head = nn.Sequential(
            nn.Linear(d.z_dim, d.hidden), nn.GELU(), nn.Linear(d.hidden, 2 * d.f_num)
        )
        self.q_proj = nn.Linear(d.embed_dim, d.q_proj)
        # +3 horizon features, +2 structured question numerics (threshold gap, direction)
        self.prop_head = nn.Sequential(
            nn.Linear(d.z_dim + d.q_proj + 5, 128), nn.GELU(), nn.Linear(128, 1)
        )

    # ---- encoder ----------------------------------------------------------
    def fuse(self, x: torch.Tensor, b_emb: torch.Tensor, b_n: torch.Tensor) -> torch.Tensor:
        b = self.bucket_proj(b_emb)  # (..., K, P)
        flat = torch.cat([x, b.flatten(-2), torch.log1p(b_n)], dim=-1)
        return self.fusion(flat)

    # ---- state ------------------------------------------------------------
    def step(self, o: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.cell(o, z)

    def filter_sequence(
        self,
        X: torch.Tensor,  # (T, f_x)
        Bemb: torch.Tensor,  # (T, K, E)
        Bn: torch.Tensor,  # (T, K)
        z0: torch.Tensor | None = None,
        bucket_dropout: float = 0.0,
        numeric_block_masks: torch.Tensor | None = None,  # (B, f_num) bool, one row per panel block
        numeric_block_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Run the GRU over history; returns Z (T, z_dim), one state per day.

        Both dropout channels force cross-modal redundancy: masked news makes occlusion
        and no-news rollouts in-distribution; masked numeric blocks force the state to
        actually read the news pathway (otherwise redundant numerics let it go deaf).
        """
        T = X.shape[0]
        z = z0 if z0 is not None else torch.zeros(1, self.dims.z_dim, device=X.device)
        if bucket_dropout > 0:
            keep = (
                torch.rand(T, self.dims.n_buckets, generator=generator) >= bucket_dropout
            ).float()
            Bemb = Bemb * keep.unsqueeze(-1)
            Bn = Bn * keep
        if numeric_block_dropout > 0 and numeric_block_masks is not None:
            nb = numeric_block_masks.shape[0]
            drop_day = torch.rand(T, generator=generator) < numeric_block_dropout
            which = torch.randint(nb, (T,), generator=generator)
            mask = torch.ones(T, X.shape[1], dtype=X.dtype)
            rows = drop_day.nonzero(as_tuple=True)[0]
            f_num = numeric_block_masks.shape[1]
            mask[rows, :f_num] = (~numeric_block_masks[which[rows]]).float()
            X = X * mask
        states = []
        for t in range(T):
            o = self.fuse(X[t : t + 1], Bemb[t : t + 1], Bn[t : t + 1])
            z = self.step(o, z)
            states.append(z)
        return torch.cat(states, dim=0)

    # ---- decoders ------------------------------------------------------------
    def obs_params(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(μ, σ) of next-day panel features. Level decoding: residual decoding was
        tried and drift-spirals over 100+ step rollouts; the origin bias of level
        decoding is corrected at rollout time instead (see rollout.py anchoring)."""
        out = self.obs_head(z)
        mu, logvar = out.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -9.0, 3.0)
        return mu, torch.exp(0.5 * logvar)

    def prop_logit(
        self,
        z: torch.Tensor,
        q_emb: torch.Tensor,
        horizon_days: torch.Tensor,
        q_num: torch.Tensor | None = None,  # (B, 2): threshold gap in sigma units, direction
    ) -> torch.Tensor:
        h = horizon_days.float().unsqueeze(-1)
        hf = torch.cat([torch.log1p(h) / 6.0, torch.sqrt(h) / 20.0, h / 365.0], dim=-1)
        if q_num is None:
            q_num = torch.zeros(z.shape[0], 2, device=z.device)
        q = self.q_proj(q_emb)
        return self.prop_head(torch.cat([z, q, hf, q_num.float()], dim=-1)).squeeze(-1)


def calendar_features(dates: pd.DatetimeIndex) -> np.ndarray:
    cal = np.zeros((len(dates), CAL_FEATURES), dtype=np.float32)
    month = dates.month.to_numpy()
    cal[:, 0] = np.sin(2 * np.pi * month / 12)
    cal[:, 1] = np.cos(2 * np.pi * month / 12)
    for k in range(5):
        cal[:, 2 + k] = (dates.weekday == k).astype(float)
    return cal


def save_model(model: WorldModel, path, version: str, metrics: dict) -> None:
    torch.save(
        {"dims": asdict(model.dims), "state_dict": model.state_dict(),
         "version": version, "metrics": metrics},
        path,
    )


def load_model(path) -> tuple[WorldModel, str, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = WorldModel(ModelDims(**ckpt["dims"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["version"], ckpt.get("metrics", {})
