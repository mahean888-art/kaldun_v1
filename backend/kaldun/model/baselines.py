"""Classical baselines, eval-only (spec §2, honest expectation): the model is
reported against them, never silently compared. Both operate on the same
published-value series the model sees, fit on the train window only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from kaldun.data.asof import AsOfTensor


class ThresholdBaselines:
    """Climatology (empirical h-day change distribution) and random-walk-Gaussian."""

    def __init__(self, tensor: AsOfTensor, train_end, horizons=(7, 30, 90, 180)):
        self.sidx = {s: i for i, s in enumerate(tensor.series_ids)}
        train_mask = np.asarray(tensor.dates <= pd.Timestamp(train_end))
        self.changes: dict[tuple[str, int], np.ndarray] = {}
        self.sigma: dict[tuple[str, int], float] = {}
        for s, j in self.sidx.items():
            lv = tensor.levels[:, j]
            for h in horizons:
                hb = max(1, int(h * 5 / 7))
                d = lv[hb:] - lv[:-hb]
                d = d[train_mask[hb:]]
                d = d[np.isfinite(d)]
                self.changes[(s, h)] = d
                self.sigma[(s, h)] = float(d.std()) or 1e-6
        self.horizons = list(horizons)

    def _h(self, horizon_days: int) -> int:
        return min(self.horizons, key=lambda h: abs(h - horizon_days))

    def climatology(self, series_id: str, current: float, horizon_days: int,
                    comparator: str, threshold: float) -> float:
        d = self.changes[(series_id, self._h(horizon_days))]
        future = current + d
        hits = future > threshold if comparator in (">", ">=") else future <= threshold
        return float((hits.sum() + 1) / (len(d) + 2))

    def rw_gauss(self, series_id: str, current: float, horizon_days: int,
                 comparator: str, threshold: float) -> float:
        s = self.sigma[(series_id, self._h(horizon_days))]
        p_above = 1.0 - norm.cdf((threshold - current) / s)
        return float(p_above if comparator in (">", ">=") else 1.0 - p_above)
